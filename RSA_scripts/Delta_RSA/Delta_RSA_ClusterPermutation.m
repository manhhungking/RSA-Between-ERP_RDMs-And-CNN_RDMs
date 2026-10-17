%% Delta RSA Analysis: Places365 vs ImageNet
% This script performs cluster-based permutation testing on Delta RSA
% to identify significant differences in scene vs object processing
%
% Delta RSA = RSA_Places365 - RSA_ImageNet
%
% Statistical Method:
% - One-sample, one-sided t-test (test if Delta RSA > 0)
% - Sign-flip permutation (10,000 permutations)
% - 1D temporal clustering (within each layer)
% - Cluster-level p-values (corrected for multiple comparisons)
%
% Parallel Computing: Enabled for fast permutation testing

clear; clc; close all;

%% ============================================================================
%  CONFIGURATION
%% ============================================================================

% Models to Analyze
MODELS = {'AlexNet', 'ResNet18', 'ResNet50'};

% Resolve all result paths from this script's location, not the current folder.
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
base_dir = fullfile(repo_dir, 'RSA_Outputs');
delta_result_root = fullfile(repo_dir, 'RSA_Difference_Significant');

% Permutation Test Parameters
NUM_PERMUTATIONS = 10000;    % Number of permutations for null distribution
CLUSTER_ALPHA = 0.05;        % Initial threshold for forming clusters
CLUSTER_P_THRESHOLD = 0.05;  % Final cluster-level significance threshold
MIN_CLUSTER_SIZE = 2;        % Minimum cluster size in timepoints
RNG_SEED = 20260907;         % Reproducible sign-flip schedule

% Generate all random sign flips on the client before PARFOR. This makes
% the parallel and serial branches use exactly the same one-sided test and
% the same reproducible Monte Carlo samples.
rng(RNG_SEED, 'twister');

fprintf('=================================================================\n');
fprintf('DELTA RSA ANALYSIS: Places365 vs ImageNet\n');
fprintf('ONE-SIDED TEST: Testing if Places365 > ImageNet (Delta > 0)\n');
fprintf('=================================================================\n');
fprintf('Models: %s\n', strjoin(MODELS, ', '));
fprintf('Permutations: %d\n', NUM_PERMUTATIONS);
fprintf('Cluster-forming threshold: p < %.3f\n', CLUSTER_ALPHA);
fprintf('Cluster significance: p < %.3f\n', CLUSTER_P_THRESHOLD);
fprintf('Minimum cluster size: %d timepoints\n', MIN_CLUSTER_SIZE);
fprintf('Random seed: %d\n', RNG_SEED);
fprintf('=================================================================\n\n');

%% ============================================================================
%  LOOP OVER ALL MODELS
%% ============================================================================

for model_idx = 1:length(MODELS)
    MODEL_NAME = MODELS{model_idx};

    fprintf('\n\n');
    fprintf('###################################################################\n');
    fprintf('###  ANALYZING MODEL: %s  (%d/%d)\n', MODEL_NAME, model_idx, length(MODELS));
    fprintf('###################################################################\n\n');

%% ============================================================================
%  LOAD RSA DATA
%% ============================================================================

% Paths to RSA results
places365_dir = fullfile(base_dir, [MODEL_NAME '-Places365'], [MODEL_NAME '-Timecourse-AllTimePoints']);
imagenet_dir = fullfile(base_dir, [MODEL_NAME '-ImageNet'], [MODEL_NAME '-Timecourse-AllTimePoints']);

% Load Places365 RSA results
fprintf('Loading Places365 RSA data...\n');
places365_file = fullfile(places365_dir, 'timecourse_RSA_results.mat');
if ~exist(places365_file, 'file')
    error('Cannot find Places365 results: %s', places365_file);
end
places_data = load(places365_file);
timecourse_RSA_places = places_data.timecourse_RSA;
fprintf('  Loaded: %s\n', places365_file);
fprintf('  Shape: [%d participants, %d layers, %d conditions, %d timepoints]\n', ...
    size(timecourse_RSA_places, 1), size(timecourse_RSA_places, 2), ...
    size(timecourse_RSA_places, 3), size(timecourse_RSA_places, 4));

% Load ImageNet RSA results
fprintf('\nLoading ImageNet RSA data...\n');
imagenet_file = fullfile(imagenet_dir, 'timecourse_RSA_results.mat');
if ~exist(imagenet_file, 'file')
    error('Cannot find ImageNet results: %s', imagenet_file);
end
imagenet_data = load(imagenet_file);
timecourse_RSA_imagenet = imagenet_data.timecourse_RSA;
fprintf('  Loaded: %s\n', imagenet_file);
fprintf('  Shape: [%d participants, %d layers, %d conditions, %d timepoints]\n', ...
    size(timecourse_RSA_imagenet, 1), size(timecourse_RSA_imagenet, 2), ...
    size(timecourse_RSA_imagenet, 3), size(timecourse_RSA_imagenet, 4));

% AlexNet legacy result files contain seven layers: the five convolutional
% feature layers followed by two classifier layers. The current RSA analysis
% is defined only on the five CNN feature layers used by the AlexNet RSA
% scripts: features_0, features_3, features_6, features_8, and features_10.
if strcmpi(MODEL_NAME, 'AlexNet')
    alexnet_cnn_layer_indices = 1:5;
    alexnet_cnn_layer_names = { ...
        'features_0', 'features_3', 'features_6', 'features_8', 'features_10'};

    num_places_layers = size(timecourse_RSA_places, 2);
    num_imagenet_layers = size(timecourse_RSA_imagenet, 2);
    if num_places_layers < numel(alexnet_cnn_layer_indices) || ...
            num_imagenet_layers < numel(alexnet_cnn_layer_indices)
        error(['AlexNet requires five CNN layers, but the input files contain ' ...
            '%d Places365 layers and %d ImageNet layers.'], ...
            num_places_layers, num_imagenet_layers);
    end

    timecourse_RSA_places = timecourse_RSA_places(:, alexnet_cnn_layer_indices, :, :);
    timecourse_RSA_imagenet = timecourse_RSA_imagenet(:, alexnet_cnn_layer_indices, :, :);

    fprintf('  AlexNet layer selection: %d/%d Places365 and %d/%d ImageNet layers\n', ...
        numel(alexnet_cnn_layer_indices), num_places_layers, ...
        numel(alexnet_cnn_layer_indices), num_imagenet_layers);
    fprintf('  Retained CNN layers: %s\n', strjoin(alexnet_cnn_layer_names, ', '));
end

% Verify dimensions match
if ~isequal(size(timecourse_RSA_places), size(timecourse_RSA_imagenet))
    error('Dimension mismatch between Places365 and ImageNet data!');
end

% Extract dimensions
num_participants = size(timecourse_RSA_places, 1);
num_layers = size(timecourse_RSA_places, 2);
num_conditions = size(timecourse_RSA_places, 3);
num_timepoints = size(timecourse_RSA_places, 4);

% Time parameters
time_window = [-100, 596];
time_values = -100:4:596;
time_indices = find(time_values >= time_window(1) & time_values <= time_window(2));
selected_times = time_values(time_indices);

% Condition names
conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};

fprintf('\n✓ Data loaded successfully\n');
fprintf('  Participants: %d\n', num_participants);
fprintf('  Layers: %d\n', num_layers);
fprintf('  Conditions: %d\n', num_conditions);
fprintf('  Timepoints: %d\n', num_timepoints);

%% ============================================================================
%  CALCULATE DELTA RSA
%% ============================================================================

fprintf('\n=================================================================\n');
fprintf('CALCULATING DELTA RSA (Places365 - ImageNet)\n');
fprintf('=================================================================\n');

% Calculate Delta RSA: Places365 - ImageNet
delta_RSA = timecourse_RSA_places - timecourse_RSA_imagenet;

% Display statistics for each condition
for cond_idx = 1:num_conditions
    condition_name = conditions{cond_idx};

    % Extract this condition's delta RSA: [participants, layers, timepoints]
    delta_cond = delta_RSA(:, :, cond_idx, :);
    delta_cond = squeeze(delta_cond);  % Remove singleton dimension

    % Calculate mean and std across participants
    mean_delta = mean(delta_cond, 1, 'omitnan');
    std_delta = std(delta_cond, 0, 1, 'omitnan');

    fprintf('\n%s:\n', condition_name);
    fprintf('  Mean Δ RSA: %.4f ± %.4f\n', mean(mean_delta(:), 'omitnan'), mean(std_delta(:), 'omitnan'));
    fprintf('  Range: [%.4f, %.4f]\n', min(mean_delta(:)), max(mean_delta(:)));
end

fprintf('\n✓ Delta RSA calculated\n');

%% ============================================================================
%  ENABLE PARALLEL COMPUTING
%% ============================================================================

fprintf('\n=================================================================\n');
fprintf('INITIALIZING PARALLEL COMPUTING\n');
fprintf('=================================================================\n');

parallel_enabled = true;
try
    % Check if parallel pool exists
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        % Start new parallel pool
        poolobj = parpool;
    end
    fprintf('✓ Parallel pool active: %d workers\n', poolobj.NumWorkers);
    parallel_enabled = true;
catch ME
    fprintf('⚠ Warning: Could not start parallel pool: %s\n', ME.message);
    fprintf('  Continuing with serial computation\n');
    parallel_enabled = false;
end

%% ============================================================================
%  CLUSTER-BASED PERMUTATION TEST
%% ============================================================================

fprintf('\n=================================================================\n');
fprintf('CLUSTER-BASED PERMUTATION TEST\n');
fprintf('=================================================================\n');

% Initialize result structure
cluster_results = struct();

for cond_idx = 1:num_conditions
    condition_name = conditions{cond_idx};
    fprintf('\n>>> Processing condition: %s\n', condition_name);

    % Extract delta RSA for this condition: [participants, layers, timepoints]
    delta_data = squeeze(delta_RSA(:, :, cond_idx, :));

    %% STEP 1: Calculate observed t-statistics
    fprintf('  Step 1/5: Computing observed t-statistics...\n');

    observed_tvals = zeros(num_layers, num_timepoints);
    observed_pvals = zeros(num_layers, num_timepoints);

    % Vectorized calculation for speed
    for layer = 1:num_layers
        layer_data = squeeze(delta_data(:, layer, :));  % [participants, timepoints]
        for tp = 1:num_timepoints
            data_point = layer_data(:, tp);
            valid_data = data_point(~isnan(data_point));

            if length(valid_data) > 1
                % One-sided test: testing if Delta > 0 (Places365 > ImageNet)
                [~, p, ~, stats] = ttest(valid_data, 0, 'Tail', 'right');
                observed_tvals(layer, tp) = stats.tstat;
                observed_pvals(layer, tp) = p;
            end
        end
    end

    %% STEP 2: Identify observed clusters (TIME-ONLY, ONE-SIDED)
    fprintf('  Step 2/5: Identifying TIME-ONLY clusters (p < %.3f, one-sided: Places365 > ImageNet)...\n', CLUSTER_ALPHA);

    % Threshold: create binary mask (only positive t-values for Places365 > ImageNet)
    suprathreshold_mask = (observed_pvals < CLUSTER_ALPHA) & (observed_tvals > 0);

    % Find connected components (1D clusters in TIME for each layer)
    observed_clusters = find_clusters_timeonly(suprathreshold_mask);

    % Calculate cluster mass for each cluster
    for ci = 1:length(observed_clusters)
        layer = observed_clusters(ci).layer;
        start_tp = observed_clusters(ci).start_timepoint;
        end_tp = observed_clusters(ci).end_timepoint;

        cluster_tvals = observed_tvals(layer, start_tp:end_tp);
        observed_clusters(ci).size = end_tp - start_tp + 1;
        observed_clusters(ci).mass = sum(cluster_tvals);  % Sum of positive t-values (one-sided)
    end

    % Filter by minimum size
    if ~isempty(observed_clusters)
        valid_clusters = [observed_clusters.size] >= MIN_CLUSTER_SIZE;
        observed_clusters = observed_clusters(valid_clusters);
    end

    fprintf('  Found %d TIME-ONLY clusters (after size filter >= %d timepoints)\n', ...
        length(observed_clusters), MIN_CLUSTER_SIZE);

    %% STEP 3: Permutation loop - CREATE NULL DISTRIBUTION
    fprintf('  Step 3/5: Running %d permutations with parallel computing...\n', NUM_PERMUTATIONS);

    null_max_cluster_mass = zeros(NUM_PERMUTATIONS, 1);
    sign_flip_matrix = 2 * (rand(NUM_PERMUTATIONS, num_participants) > 0.5) - 1;

    % Setup progress tracking for parallel
    if parallel_enabled
        D = parallel.pool.DataQueue;
        afterEach(D, @(~) fprintf('.'));
        fprintf('  Progress (each dot = 100 permutations): ');
    end

    tic;
    if parallel_enabled
        parfor perm = 1:NUM_PERMUTATIONS
            % Reproducible sign-flip for each participant
            sign_flips = sign_flip_matrix(perm, :)';
            perm_data = delta_data .* sign_flips;

            % Calculate permuted t-statistics (VECTORIZED for speed)
            perm_tvals = zeros(num_layers, num_timepoints);

            % Vectorized t-statistic calculation
            perm_means = squeeze(mean(perm_data, 1, 'omitnan'));
            perm_stds = squeeze(std(perm_data, 0, 1, 'omitnan'));
            n_valid = sum(~isnan(perm_data), 1);
            perm_tvals = (perm_means ./ (perm_stds ./ sqrt(squeeze(n_valid))));
            perm_tvals(isnan(perm_tvals)) = 0;

            % One-sided cluster-forming threshold: Delta RSA > 0.
            t_threshold = tinv(1 - CLUSTER_ALPHA, num_participants - 1);
            perm_mask = perm_tvals > t_threshold;

            % Find clusters in permuted data
            perm_clusters = find_clusters_timeonly(perm_mask);

            % Calculate cluster masses and find maximum
            if ~isempty(perm_clusters)
                perm_masses = zeros(length(perm_clusters), 1);
                for ci = 1:length(perm_clusters)
                    cluster_layer = perm_clusters(ci).layer;
                    start_tp = perm_clusters(ci).start_timepoint;
                    end_tp = perm_clusters(ci).end_timepoint;
                    cluster_tvals = perm_tvals(cluster_layer, start_tp:end_tp);
                    perm_masses(ci) = sum(cluster_tvals);
                end
                null_max_cluster_mass(perm) = max(perm_masses);
            else
                null_max_cluster_mass(perm) = 0;
            end

            % Update progress every 100 permutations
            if mod(perm, 100) == 0
                send(D, perm);
            end
        end
        fprintf('\n');
    else
        % Serial version (fallback)
        fprintf('  Progress: ');
        for perm = 1:NUM_PERMUTATIONS
            % Use the same reproducible schedule as the parallel branch.
            sign_flips = sign_flip_matrix(perm, :)';
            perm_data = delta_data .* sign_flips;

            % Calculate permuted t-statistics (VECTORIZED for speed)
            perm_tvals = zeros(num_layers, num_timepoints);

            % Vectorized t-statistic calculation
            perm_means = squeeze(mean(perm_data, 1, 'omitnan'));
            perm_stds = squeeze(std(perm_data, 0, 1, 'omitnan'));
            n_valid = sum(~isnan(perm_data), 1);
            perm_tvals = (perm_means ./ (perm_stds ./ sqrt(squeeze(n_valid))));
            perm_tvals(isnan(perm_tvals)) = 0;

            % Threshold permuted t-values (one-sided: only positive)
            t_threshold = tinv(1 - CLUSTER_ALPHA, num_participants - 1);
            perm_mask = perm_tvals > t_threshold;

            % Find clusters in permuted data
            perm_clusters = find_clusters_timeonly(perm_mask);

            % Calculate cluster masses and find maximum
            if ~isempty(perm_clusters)
                perm_masses = zeros(length(perm_clusters), 1);
                for ci = 1:length(perm_clusters)
                    cluster_layer = perm_clusters(ci).layer;
                    start_tp = perm_clusters(ci).start_timepoint;
                    end_tp = perm_clusters(ci).end_timepoint;
                    cluster_tvals = perm_tvals(cluster_layer, start_tp:end_tp);
                    perm_masses(ci) = sum(cluster_tvals);  % Sum positive t-values only
                end
                null_max_cluster_mass(perm) = max(perm_masses);
            else
                null_max_cluster_mass(perm) = 0;
            end

            % Show progress every 100 permutations
            if mod(perm, 100) == 0
                fprintf('%d/%d ', perm, NUM_PERMUTATIONS);
            end
        end
        fprintf('\n');
    end

    perm_time = toc;
    fprintf('  Permutation complete in %.1f seconds\n', perm_time);

    %% STEP 4: Calculate cluster-level p-values
    fprintf('  Step 4/5: Computing cluster-level p-values...\n');

    for ci = 1:length(observed_clusters)
        obs_mass = observed_clusters(ci).mass;
        % Add-one Monte Carlo correction: p-values are never spuriously 0.
        p_val = (sum(null_max_cluster_mass >= obs_mass) + 1) / ...
            (NUM_PERMUTATIONS + 1);
        observed_clusters(ci).pval = p_val;
    end

    % Identify significant clusters
    if ~isempty(observed_clusters)
        significant_mask = [observed_clusters.pval] < CLUSTER_P_THRESHOLD;
        num_significant = sum(significant_mask);
    else
        num_significant = 0;
    end

    fprintf('  Significant TIME-ONLY clusters (p < %.3f): %d/%d\n', ...
        CLUSTER_P_THRESHOLD, num_significant, length(observed_clusters));

    %% STEP 5: Save results
    fprintf('  Step 5/5: Saving results...\n');

    cluster_results.(condition_name).observed_tvals = observed_tvals;
    cluster_results.(condition_name).observed_clusters = observed_clusters;
    cluster_results.(condition_name).null_distribution = null_max_cluster_mass;
    cluster_results.(condition_name).num_significant = num_significant;
    if ~isempty(observed_clusters)
        cluster_results.(condition_name).significant_indices = find(significant_mask);
    else
        cluster_results.(condition_name).significant_indices = [];
    end
end

%% ============================================================================
%  SAVE RESULTS
%% ============================================================================

fprintf('\n=================================================================\n');
fprintf('SAVING RESULTS\n');
fprintf('=================================================================\n');

% Create model-specific output directory
result_dir = fullfile(delta_result_root, MODEL_NAME);
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

% Save comprehensive results
result_file = fullfile(result_dir, sprintf('%s_DeltaRSA_ClusterPermutation_Results.mat', MODEL_NAME));
save(result_file, 'cluster_results', 'delta_RSA', 'NUM_PERMUTATIONS', ...
    'CLUSTER_ALPHA', 'CLUSTER_P_THRESHOLD', 'MIN_CLUSTER_SIZE', ...
    'RNG_SEED', 'conditions', 'selected_times', 'num_layers', '-v7.3');

fprintf('✓ Results saved to: %s\n', result_file);

% Create summary report
create_summary_report(cluster_results, result_dir, MODEL_NAME, conditions);

% Create visualization
create_delta_rsa_visualization(cluster_results, selected_times, num_layers, ...
    result_dir, MODEL_NAME, conditions);

% Create mean RSA timecourse plots (like IEEE Access Figure)
create_mean_rsa_timecourse(timecourse_RSA_places, timecourse_RSA_imagenet, ...
    delta_RSA, selected_times, num_layers, result_dir, MODEL_NAME, conditions, cluster_results);

fprintf('\n=================================================================\n');
fprintf('DELTA RSA ANALYSIS COMPLETE!\n');
fprintf('=================================================================\n');
fprintf('Results saved to: %s\n', result_dir);

end  % End of model loop

fprintf('\n\n');
fprintf('###################################################################\n');
fprintf('###  ALL MODELS COMPLETED  ###\n');
fprintf('###################################################################\n');
fprintf('Results saved in separate folders under:\n');
fprintf('  %s\n', delta_result_root);

%% ============================================================================
%  HELPER FUNCTIONS
%% ============================================================================

function clusters = find_clusters_timeonly(binary_mask)
    % Find 1D temporal clusters within each layer independently
    % Input: binary_mask [layers × timepoints]
    % Output: struct array with fields: layer, start_timepoint, end_timepoint

    clusters = struct('layer', {}, 'start_timepoint', {}, 'end_timepoint', {});

    num_layers = size(binary_mask, 1);

    for layer = 1:num_layers
        layer_mask = binary_mask(layer, :);

        % Find connected components in 1D
        in_cluster = false;
        start_tp = 0;

        for tp = 1:length(layer_mask)
            if layer_mask(tp) && ~in_cluster
                % Start of new cluster
                start_tp = tp;
                in_cluster = true;
            elseif ~layer_mask(tp) && in_cluster
                % End of cluster
                clusters(end+1).layer = layer;
                clusters(end).start_timepoint = start_tp;
                clusters(end).end_timepoint = tp - 1;
                in_cluster = false;
            end
        end

        % Handle cluster at end
        if in_cluster
            clusters(end+1).layer = layer;
            clusters(end).start_timepoint = start_tp;
            clusters(end).end_timepoint = length(layer_mask);
        end
    end
end

function create_summary_report(cluster_results, save_dir, model_name, conditions)
    % Create text summary report

    report_file = fullfile(save_dir, sprintf('%s_DeltaRSA_Summary.txt', model_name));
    fid = fopen(report_file, 'w');

    fprintf(fid, '=================================================================\n');
    fprintf(fid, 'DELTA RSA CLUSTER PERMUTATION TEST SUMMARY\n');
    fprintf(fid, 'Model: %s\n', model_name);
    fprintf(fid, 'Analysis: Places365 vs ImageNet\n');
    fprintf(fid, 'Test Type: ONE-SIDED (Testing if Places365 > ImageNet)\n');
    fprintf(fid, '=================================================================\n\n');

    for cond_idx = 1:length(conditions)
        condition_name = conditions{cond_idx};
        results = cluster_results.(condition_name);

        fprintf(fid, '\n--- %s ---\n', upper(condition_name));
        fprintf(fid, 'Total clusters found: %d\n', length(results.observed_clusters));
        fprintf(fid, 'Significant clusters (p < 0.05): %d\n\n', results.num_significant);

        if results.num_significant > 0
            sig_indices = results.significant_indices;
            sig_clusters = results.observed_clusters(sig_indices);

            fprintf(fid, 'Significant Clusters:\n');
            for ci = 1:length(sig_clusters)
                cluster = sig_clusters(ci);
                fprintf(fid, '  Cluster %d:\n', ci);
                fprintf(fid, '    Layer: %d\n', cluster.layer);
                fprintf(fid, '    Timepoints: %d - %d\n', cluster.start_timepoint, cluster.end_timepoint);
                fprintf(fid, '    Size: %d timepoints\n', cluster.size);
                fprintf(fid, '    Mass: %.2f\n', cluster.mass);
                fprintf(fid, '    P-value: %.4f\n\n', cluster.pval);
            end
        else
            fprintf(fid, 'No significant clusters found.\n');
        end
    end

    fclose(fid);
    fprintf('✓ Summary report saved: %s\n', report_file);
end

function create_delta_rsa_visualization(cluster_results, times, num_layers, save_dir, model_name, conditions)
    % Create 4-panel visualization (one per condition)

    % Create large figure (publication quality)
    fig = figure('Position', [100, 100, 2000, 1600], 'Color', 'white');

    titles = {'Good-Attended Condition', 'Bad-Attended Condition', ...
        'Good-Distracted Condition', 'Bad-Distracted Condition'};

    for cond_idx = 1:length(conditions)
        condition_name = conditions{cond_idx};
        results = cluster_results.(condition_name);

        subplot(2, 2, cond_idx);

        % Plot t-value heatmap
        imagesc(times, 1:num_layers, results.observed_tvals);
        set(gca, 'YDir', 'reverse');  % Reverse y-axis (18 at top, 1 at bottom)

        % Create red-blue colormap (blue=negative, white=zero, red=positive)
        n = 64;
        blue_to_white = [linspace(0,1,n/2)', linspace(0,1,n/2)', ones(n/2,1)];
        white_to_red = [ones(n/2,1), linspace(1,0,n/2)', linspace(1,0,n/2)'];
        redblue_cmap = [blue_to_white; white_to_red];
        colormap(redblue_cmap);

        clim([-max(abs(results.observed_tvals(:))), max(abs(results.observed_tvals(:)))]);

        % Colorbar with formatting
        cb = colorbar;
        cb.Label.String = {'Δ t-statistic', '(Places365 - ImageNet)'};
        cb.Label.FontSize = 15;
        cb.FontSize = 14;

        % Title and axis labels with matching font sizes
        title(titles{cond_idx}, 'FontSize', 17, 'FontWeight', 'bold');
        xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
        ylabel('CNN Layer', 'FontSize', 16, 'FontWeight', 'bold');

        % Overlay significant clusters
        hold on;
        if results.num_significant > 0
            sig_indices = results.significant_indices;
            sig_clusters = results.observed_clusters(sig_indices);

            for ci = 1:length(sig_clusters)
                cluster = sig_clusters(ci);
                layer = cluster.layer;
                start_time = times(cluster.start_timepoint);
                end_time = times(cluster.end_timepoint);

                % Draw thick horizontal line
                plot([start_time, end_time], [layer, layer], 'k-', 'LineWidth', 3);
            end
        end
        hold off;

        % Set axis font size
        set(gca, 'FontSize', 13);
    end

    % Adjust spacing between subplots
    set(gcf, 'Units', 'normalized');
    for cond_idx = 1:4
        subplot(2, 2, cond_idx);
        pos = get(gca, 'Position');

        % Adjust based on position (top row vs bottom row)
        if cond_idx <= 2  % Top row
            pos(2) = pos(2) - 0.05;  % Move down more to create space for title
            pos(4) = pos(4) * 1.08;  % Slightly taller
        else  % Bottom row
            pos(2) = pos(2) - 0.04;  % Move down slightly
            pos(4) = pos(4) * 1.08;  % Slightly taller
        end

        % Make wider (all subplots)
        pos(3) = pos(3) * 1.10;

        set(gca, 'Position', pos);
    end

    % Add super title with analysis details
    sgtitle({sprintf('%s: Delta RSA (Places365 - ImageNet)', model_name), ...
             'Black lines = significant clusters where Places365 > ImageNet (p < 0.05, one-sided, permutation-corrected)'}, ...
        'FontSize', 16, 'FontWeight', 'bold');

    % Save figure
    fig_file = fullfile(save_dir, sprintf('%s_DeltaRSA_AllConditions.png', model_name));
    saveas(gcf, fig_file);
    fprintf('✓ Visualization saved: %s\n', fig_file);

    close(gcf);
end

function create_mean_rsa_timecourse(rsa_places, rsa_imagenet, delta_rsa, times, num_layers, save_dir, model_name, conditions, cluster_results)
    % Create timecourse plots similar to IEEE Access Figure
    % Panel 1: Mean RSA for Places365 and ImageNet
    % Panel 2: Delta RSA (Places365 - ImageNet) with significant clusters highlighted

    condition_titles = {'Good-Attended Condition', 'Bad-Attended Condition', ...
        'Good-Distracted Condition', 'Bad-Distracted Condition'};
    pair_labels = {'Good-attended', 'Bad-attended', ...
        'Good-distracted', 'Bad-distracted'};

    for cond_idx = 1:length(conditions)
        condition_name = conditions{cond_idx};

        % Extract data for this condition
        places_cond = squeeze(rsa_places(:, :, cond_idx, :));  % [participants, layers, timepoints]
        imagenet_cond = squeeze(rsa_imagenet(:, :, cond_idx, :));
        delta_cond = squeeze(delta_rsa(:, :, cond_idx, :));

        % Average across layers to get grand mean timecourse
        places_mean_time = squeeze(mean(mean(places_cond, 1, 'omitnan'), 2, 'omitnan'));  % [timepoints]
        imagenet_mean_time = squeeze(mean(mean(imagenet_cond, 1, 'omitnan'), 2, 'omitnan'));
        delta_mean_time = squeeze(mean(mean(delta_cond, 1, 'omitnan'), 2, 'omitnan'));

        % Ensure row vectors
        places_mean_time = places_mean_time(:)';
        imagenet_mean_time = imagenet_mean_time(:)';
        delta_mean_time = delta_mean_time(:)';
        times_row = times(:)';

        % Calculate SEM across participants and layers
        places_sem = squeeze(std(reshape(places_cond, [], length(times)), 0, 1, 'omitnan') / ...
            sqrt(size(places_cond, 1) * size(places_cond, 2)));
        imagenet_sem = squeeze(std(reshape(imagenet_cond, [], length(times)), 0, 1, 'omitnan') / ...
            sqrt(size(imagenet_cond, 1) * size(imagenet_cond, 2)));
        delta_sem = squeeze(std(reshape(delta_cond, [], length(times)), 0, 1, 'omitnan') / ...
            sqrt(size(delta_cond, 1) * size(delta_cond, 2)));

        % Ensure row vectors
        places_sem = places_sem(:)';
        imagenet_sem = imagenet_sem(:)';
        delta_sem = delta_sem(:)';

        % Get significant clusters for this condition
        results = cluster_results.(condition_name);
        sig_clusters = [];
        if results.num_significant > 0
            sig_indices = results.significant_indices;
            sig_clusters = results.observed_clusters(sig_indices);
        end

        % Calculate statistics
        pct_places_better = sum(delta_mean_time > 0) / length(delta_mean_time) * 100;
        mean_delta = mean(delta_mean_time, 'omitnan');

        % Create figure
        fig = figure('Position', [100, 100, 1800, 700], 'Color', 'white');

        % Panel 1: Mean RSA timecourse
        subplot(1, 2, 1);
        hold on;

        % Plot Places365
        patch([times_row, fliplr(times_row)], ...
              [places_mean_time + places_sem, fliplr(places_mean_time - places_sem)], ...
              [0.2 0.8 0.2], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        plot(times_row, places_mean_time, 'Color', [0.2 0.8 0.2], 'LineWidth', 2.5);

        % Plot ImageNet
        patch([times_row, fliplr(times_row)], ...
              [imagenet_mean_time + imagenet_sem, fliplr(imagenet_mean_time - imagenet_sem)], ...
              [0.8 0.2 0.2], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        plot(times_row, imagenet_mean_time, 'Color', [0.8 0.2 0.2], 'LineWidth', 2.5);

        % Styling
        xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
        ylabel('Spearman''s ρ', 'FontSize', 16, 'FontWeight', 'bold');
        title(sprintf('Mean RSA Timecourse: %s', condition_titles{cond_idx}), ...
            'FontSize', 17, 'FontWeight', 'bold');
        legend({'', 'Places365', '', 'ImageNet'}, 'Location', 'best', ...
            'FontSize', 14, 'Box', 'off');
        xlim([times(1) times(end)]);
        grid on;
        set(gca, 'FontSize', 13);

        % Add vertical line at 0 ms
        plot([0 0], ylim, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        hold off;

        % Panel 2: Delta RSA (Places365 - ImageNet)
        subplot(1, 2, 2);
        hold on;

        % Highlight significant clusters with colored background
        y_lim_temp = [min(delta_mean_time - delta_sem) - 0.001, max(delta_mean_time + delta_sem) + 0.001];
        for ci = 1:length(sig_clusters)
            cluster = sig_clusters(ci);
            start_time = times_row(cluster.start_timepoint);
            end_time = times_row(cluster.end_timepoint);

            % Draw light yellow background for significant periods
            patch([start_time, end_time, end_time, start_time], ...
                  [y_lim_temp(1), y_lim_temp(1), y_lim_temp(2), y_lim_temp(2)], ...
                  [1 1 0.8], 'FaceAlpha', 0.3, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        end

        % Plot delta with shaded error
        patch([times_row, fliplr(times_row)], ...
              [delta_mean_time + delta_sem, fliplr(delta_mean_time - delta_sem)], ...
              [0.3 0.5 0.8], 'FaceAlpha', 0.3, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        plot(times_row, delta_mean_time, 'Color', [0.3 0.5 0.8], 'LineWidth', 2.5);

        % Add zero line
        plot([times_row(1) times_row(end)], [0 0], 'k:', 'LineWidth', 1.5, 'HandleVisibility', 'off');

        % Styling
        xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
        ylabel('Δ Spearman''s ρ (Places365 - ImageNet)', 'FontSize', 16, 'FontWeight', 'bold');
        title({sprintf('Difference: %s', condition_titles{cond_idx}), ...
               sprintf('Mean Δ=%.4f | P365>ImgNet: %.1f%% | Sig.Clust: %d', ...
                       mean_delta, pct_places_better, length(sig_clusters))}, ...
            'FontSize', 13, 'FontWeight', 'bold');
        xlim([times_row(1) times_row(end)]);
        ylim(y_lim_temp);
        grid on;
        set(gca, 'FontSize', 13, 'Position', get(gca, 'Position') .* [1 1 1 0.92]);

        % Add vertical line at 0 ms
        plot([0 0], ylim, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        hold off;

        % Super title
        sgtitle(sprintf('%s: %s – Mean RSA Comparison', model_name, condition_titles{cond_idx}), ...
            'FontSize', 18, 'FontWeight', 'bold');

        % Save figure
        fig_file = fullfile(save_dir, sprintf('%s_MeanRSA_Timecourse_%s.png', ...
            model_name, strrep(condition_name, ' ', '_')));
        saveas(fig, fig_file);
        fprintf('✓ Mean RSA timecourse saved: %s\n', fig_file);

        close(fig);
    end

    % Create layer-specific heatmap visualization
    create_layer_heatmap(rsa_places, rsa_imagenet, delta_rsa, times, num_layers, ...
        save_dir, model_name, conditions, pair_labels);
end

function create_layer_heatmap(rsa_places, rsa_imagenet, delta_rsa, times, num_layers, save_dir, model_name, conditions, titles)
    % Create heatmap showing RSA values across layers and time
    % Load individual model cluster results to overlay

    script_dir = fileparts(mfilename('fullpath'));
    repo_dir = fileparts(fileparts(script_dir));
    rsa_outputs_dir = fullfile(repo_dir, 'RSA_Outputs');

    % Load Places365 cluster results
    places_cluster_file = fullfile(rsa_outputs_dir, ...
        [model_name '-Places365'], [model_name '-Timecourse-ClusterPermutation-TimeOnly'], ...
        'cluster_permutation_results.mat');

    % Load ImageNet cluster results
    imagenet_cluster_file = fullfile(rsa_outputs_dir, ...
        [model_name '-ImageNet'], [model_name '-Timecourse-ClusterPermutation-TimeOnly'], ...
        'cluster_permutation_results.mat');

    places_clusters_exist = exist(places_cluster_file, 'file');
    imagenet_clusters_exist = exist(imagenet_cluster_file, 'file');

    if places_clusters_exist
        places_cluster_data = load(places_cluster_file);
        places_cluster_results = places_cluster_data.cluster_results;
    else
        places_cluster_results = [];
    end

    if imagenet_clusters_exist
        imagenet_cluster_data = load(imagenet_cluster_file);
        imagenet_cluster_results = imagenet_cluster_data.cluster_results;
    else
        imagenet_cluster_results = [];
    end

    fig = figure('Position', [100, 100, 2000, 1400], 'Color', 'white');

    for cond_idx = 1:length(conditions)
        condition_name = conditions{cond_idx};

        % Average across participants
        places_avg = squeeze(mean(rsa_places(:, :, cond_idx, :), 1, 'omitnan'));  % [layers, timepoints]
        imagenet_avg = squeeze(mean(rsa_imagenet(:, :, cond_idx, :), 1, 'omitnan'));
        delta_avg = squeeze(mean(delta_rsa(:, :, cond_idx, :), 1, 'omitnan'));

        % Row 1: Places365
        subplot(4, 3, (cond_idx-1)*3 + 1);
        imagesc(times, 1:num_layers, places_avg);
        set(gca, 'YDir', 'reverse');

        % Use symmetric colormap for RSA values (can be negative)
        colormap(gca, parula);
        cb = colorbar;
        cb.Label.String = 'Spearman''s ρ';
        cb.FontSize = 11;
        caxis([min(places_avg(:)) max(places_avg(:))]);

        % Overlay significant clusters from Places365 analysis
        hold on;
        if ~isempty(places_cluster_results) && isfield(places_cluster_results, condition_name)
            results_places = places_cluster_results.(condition_name);
            if isfield(results_places, 'significant_mask') && sum(results_places.significant_mask) > 0
                sig_indices = find(results_places.significant_mask);
                sig_clusters = results_places.observed_clusters(sig_indices);

                for ci = 1:length(sig_clusters)
                    cluster = sig_clusters(ci);
                    layer_idx = cluster.layer;
                    time_range = cluster.time_range;

                    % Draw black horizontal line
                    plot(times(time_range), [layer_idx layer_idx], 'k-', 'LineWidth', 2);
                end
            end
        end
        hold off;

        xlabel('Time (ms)', 'FontSize', 12, 'FontWeight', 'bold');
        ylabel('Layer', 'FontSize', 12, 'FontWeight', 'bold');
        title(sprintf('%s – Places365', titles{cond_idx}), 'FontSize', 13, 'FontWeight', 'bold');
        set(gca, 'FontSize', 11);

        % Row 2: ImageNet
        subplot(4, 3, (cond_idx-1)*3 + 2);
        imagesc(times, 1:num_layers, imagenet_avg);
        set(gca, 'YDir', 'reverse');

        % Use symmetric colormap for RSA values (can be negative)
        colormap(gca, parula);
        cb = colorbar;
        cb.Label.String = 'Spearman''s ρ';
        cb.FontSize = 11;
        caxis([min(imagenet_avg(:)) max(imagenet_avg(:))]);

        % Overlay significant clusters from ImageNet analysis
        hold on;
        if ~isempty(imagenet_cluster_results) && isfield(imagenet_cluster_results, condition_name)
            results_imagenet = imagenet_cluster_results.(condition_name);
            if isfield(results_imagenet, 'significant_mask') && sum(results_imagenet.significant_mask) > 0
                sig_indices = find(results_imagenet.significant_mask);
                sig_clusters = results_imagenet.observed_clusters(sig_indices);

                for ci = 1:length(sig_clusters)
                    cluster = sig_clusters(ci);
                    layer_idx = cluster.layer;
                    time_range = cluster.time_range;

                    % Draw black horizontal line
                    plot(times(time_range), [layer_idx layer_idx], 'k-', 'LineWidth', 2);
                end
            end
        end
        hold off;

        xlabel('Time (ms)', 'FontSize', 12, 'FontWeight', 'bold');
        ylabel('Layer', 'FontSize', 12, 'FontWeight', 'bold');
        title(sprintf('%s – ImageNet', titles{cond_idx}), 'FontSize', 13, 'FontWeight', 'bold');
        set(gca, 'FontSize', 11);

        % Row 3: Delta (Places - ImageNet)
        subplot(4, 3, (cond_idx-1)*3 + 3);
        imagesc(times, 1:num_layers, delta_avg);
        set(gca, 'YDir', 'reverse');

        % Red-blue colormap for difference
        n = 64;
        blue_to_white = [linspace(0,1,n/2)', linspace(0,1,n/2)', ones(n/2,1)];
        white_to_red = [ones(n/2,1), linspace(1,0,n/2)', linspace(1,0,n/2)'];
        colormap(gca, [blue_to_white; white_to_red]);

        cb = colorbar;
        cb.Label.String = 'Δ ρ';
        cb.FontSize = 11;
        max_abs = max(abs(delta_avg(:)));
        caxis([-max_abs max_abs]);
        xlabel('Time (ms)', 'FontSize', 12, 'FontWeight', 'bold');
        ylabel('Layer', 'FontSize', 12, 'FontWeight', 'bold');
        title(sprintf('%s – Δ (P365 – ImageNet)', titles{cond_idx}), 'FontSize', 13, 'FontWeight', 'bold');
        set(gca, 'FontSize', 11);
    end

    % Super title
    sgtitle(sprintf('%s: RSA Heatmaps Across Layers and Time', model_name), ...
        'FontSize', 16, 'FontWeight', 'bold');

    % Save figure
    fig_file = fullfile(save_dir, sprintf('%s_RSA_LayerHeatmap_AllConditions.png', model_name));
    saveas(fig, fig_file);
    fprintf('✓ Layer heatmap saved: %s\n', fig_file);

    close(fig);
end
