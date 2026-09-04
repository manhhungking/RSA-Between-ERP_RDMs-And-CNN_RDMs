%% Time-Course RSA with Cluster-Based Permutation Testing (SLIDING WINDOW)
% This script performs time-course RSA between CNN layers and ERP data
% Statistical analysis: Cluster-based permutation test (Maris & Oostenveld 2007)
%
% *** SLIDING WINDOW APPROACH ***
% Key difference from TimeOnly version:
% - Uses sliding windows of 12ms (3 samples at 250Hz)
% - Step size: 4ms (1-sample hop)
% - Window range: -100 to 600ms
% - RSA computed by averaging across window samples
%
% IMPORTANT: This implements TRUE permutation testing with shuffling
% Unlike the FDR-based approach, this:
% 1. Creates null distribution by shuffling participant labels
% 2. Computes cluster-level p-values
% 3. Controls family-wise error rate at cluster level
%
% RSA CACHING FEATURE:
% - Uses same cache as other scripts (single-timepoint RSA values)
% - Sliding windows are created from cached single-timepoint data

clear; clc; close all;

%% ============================================================================
%  SLIDING WINDOW PARAMETERS
%% ============================================================================

% Sliding Window Configuration
WINDOW_DURATION = 12;        % Window duration in ms
WINDOW_SIZE = 3;             % Number of samples (12ms / 4ms = 3 samples at 250Hz)
WINDOW_STEP = 4;             % Step size in ms (1-sample hop)
TIME_START = -100;           % Start time in ms
TIME_END = 600;              % End time in ms

% Permutation Test Parameters
NUM_PERMUTATIONS = 10000;    % 10,000 permutations for final analysis
CLUSTER_ALPHA = 0.05;        % Initial threshold for forming clusters (uncorrected)
CLUSTER_P_THRESHOLD = 0.05;  % Final cluster-level significance threshold
MIN_CLUSTER_SIZE = 2;        % Minimum cluster size (WINDOWS)

fprintf('=================================================================\n');
fprintf('CLUSTER-BASED PERMUTATION TEST - SLIDING WINDOW APPROACH\n');
fprintf('=================================================================\n');
fprintf('Window duration: %d ms (%d samples)\n', WINDOW_DURATION, WINDOW_SIZE);
fprintf('Window step: %d ms (1-sample hop)\n', WINDOW_STEP);
fprintf('Time range: %d-%d ms\n', TIME_START, TIME_END);
fprintf('Number of permutations: %d\n', NUM_PERMUTATIONS);
fprintf('Initial cluster-forming threshold: p < %.3f (uncorrected)\n', CLUSTER_ALPHA);
fprintf('Minimum cluster size: %d windows\n', MIN_CLUSTER_SIZE);
fprintf('Final cluster significance: p < %.3f (permutation-corrected)\n', CLUSTER_P_THRESHOLD);
fprintf('=================================================================\n\n');

%% Initialize EEGLAB and ERPLAB
fprintf('Initializing EEGLAB and ERPLAB...\n');

if exist('eeglab', 'file') == 2
    fprintf('Starting EEGLAB...\n');
    eeglab;

    if exist('pop_loaderp', 'file') ~= 2
        error('ERPLAB is not properly installed or not in MATLAB path.');
    end

    fprintf('EEGLAB and ERPLAB successfully initialized.\n');
else
    error('EEGLAB is not found in MATLAB path.');
end

%% Configuration
rsm_dir = 'D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA\RSM_files\ResNet50-Places365';

% ResNet50 layer files (49 layers)
rsm_files = [
    "conv1.mat"; "layer1_0_conv1.mat"; "layer1_0_conv2.mat"; "layer1_0_conv3.mat";
    "layer1_1_conv1.mat"; "layer1_1_conv2.mat"; "layer1_1_conv3.mat";
    "layer1_2_conv1.mat"; "layer1_2_conv2.mat"; "layer1_2_conv3.mat";
    "layer2_0_conv1.mat"; "layer2_0_conv2.mat"; "layer2_0_conv3.mat";
    "layer2_1_conv1.mat"; "layer2_1_conv2.mat"; "layer2_1_conv3.mat";
    "layer2_2_conv1.mat"; "layer2_2_conv2.mat"; "layer2_2_conv3.mat";
    "layer2_3_conv1.mat"; "layer2_3_conv2.mat"; "layer2_3_conv3.mat";
    "layer3_0_conv1.mat"; "layer3_0_conv2.mat"; "layer3_0_conv3.mat";
    "layer3_1_conv1.mat"; "layer3_1_conv2.mat"; "layer3_1_conv3.mat";
    "layer3_2_conv1.mat"; "layer3_2_conv2.mat"; "layer3_2_conv3.mat";
    "layer3_3_conv1.mat"; "layer3_3_conv2.mat"; "layer3_3_conv3.mat";
    "layer3_4_conv1.mat"; "layer3_4_conv2.mat"; "layer3_4_conv3.mat";
    "layer3_5_conv1.mat"; "layer3_5_conv2.mat"; "layer3_5_conv3.mat";
    "layer4_0_conv1.mat"; "layer4_0_conv2.mat"; "layer4_0_conv3.mat";
    "layer4_1_conv1.mat"; "layer4_1_conv2.mat"; "layer4_1_conv3.mat";
    "layer4_2_conv1.mat"; "layer4_2_conv2.mat"; "layer4_2_conv3.mat"
];

rsm_layers = [
    "conv1"; "layer1_0_conv1"; "layer1_0_conv2"; "layer1_0_conv3";
    "layer1_1_conv1"; "layer1_1_conv2"; "layer1_1_conv3";
    "layer1_2_conv1"; "layer1_2_conv2"; "layer1_2_conv3";
    "layer2_0_conv1"; "layer2_0_conv2"; "layer2_0_conv3";
    "layer2_1_conv1"; "layer2_1_conv2"; "layer2_1_conv3";
    "layer2_2_conv1"; "layer2_2_conv2"; "layer2_2_conv3";
    "layer2_3_conv1"; "layer2_3_conv2"; "layer2_3_conv3";
    "layer3_0_conv1"; "layer3_0_conv2"; "layer3_0_conv3";
    "layer3_1_conv1"; "layer3_1_conv2"; "layer3_1_conv3";
    "layer3_2_conv1"; "layer3_2_conv2"; "layer3_2_conv3";
    "layer3_3_conv1"; "layer3_3_conv2"; "layer3_3_conv3";
    "layer3_4_conv1"; "layer3_4_conv2"; "layer3_4_conv3";
    "layer3_5_conv1"; "layer3_5_conv2"; "layer3_5_conv3";
    "layer4_0_conv1"; "layer4_0_conv2"; "layer4_0_conv3";
    "layer4_1_conv1"; "layer4_1_conv2"; "layer4_1_conv3";
    "layer4_2_conv1"; "layer4_2_conv2"; "layer4_2_conv3"
];

%% Initialize Result Directory
result_dir = '../RSA_Results/ResNet50-Timecourse-ClusterPermutation-SlidingWindow';
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

%% Setup parameters
conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
num_conditions = length(conditions);
num_layers = length(rsm_files);
num_participants = 34;

%% ============================================================================
%  LOAD CACHED RSA DATA
%% ============================================================================

rsa_cache_file = 'RSA_timecourse_data_cache.mat';

if ~exist(rsa_cache_file, 'file')
    error(['RSA cache file not found! Please run Timecourse_RSA_ResNet50_ClusterPermutation_TimeOnly.m first\n' ...
           'to generate the cache file: %s'], rsa_cache_file);
end

fprintf('\n========================================\n');
fprintf('LOADING CACHED RSA VALUES\n');
fprintf('========================================\n');
fprintf('Cache file: %s\n', rsa_cache_file);

cached_data = load(rsa_cache_file);
timecourse_RSA = cached_data.timecourse_RSA;

fprintf('Loaded RSA data: %d participants × %d layers × %d conditions × %d timepoints\n', ...
    size(timecourse_RSA, 1), size(timecourse_RSA, 2), size(timecourse_RSA, 3), size(timecourse_RSA, 4));

%% ============================================================================
%  CREATE SLIDING WINDOWS
%% ============================================================================

fprintf('\n========================================\n');
fprintf('CREATING SLIDING WINDOWS\n');
fprintf('========================================\n');

% Original timepoints: -100:4:596
time_values = -100:4:596;

% Find timepoints within our range [0, 600]
valid_time_mask = time_values >= TIME_START & time_values <= TIME_END;
valid_time_values = time_values(valid_time_mask);
valid_time_indices = find(valid_time_mask);

% Create sliding windows
window_centers = [];
window_indices = {};
window_id = 0;

% Start from first possible window center
for center_time = TIME_START:WINDOW_STEP:TIME_END
    % Find indices for this window
    window_start = center_time - WINDOW_DURATION/2;
    window_end = center_time + WINDOW_DURATION/2;

    % Find timepoints within this window
    in_window = valid_time_values >= window_start & valid_time_values < window_end;
    win_indices = valid_time_indices(in_window);

    % Only keep windows with exactly WINDOW_SIZE samples
    if length(win_indices) == WINDOW_SIZE
        window_id = window_id + 1;
        window_centers(window_id) = center_time;
        window_indices{window_id} = win_indices;
    end
end

num_windows = length(window_centers);

fprintf('Created %d sliding windows\n', num_windows);
fprintf('Window centers: %d to %d ms\n', min(window_centers), max(window_centers));
fprintf('Each window: %d samples (%.1f ms)\n', WINDOW_SIZE, WINDOW_DURATION);

%% ============================================================================
%  COMPUTE WINDOWED RSA VALUES
%% ============================================================================

fprintf('\n========================================\n');
fprintf('COMPUTING WINDOWED RSA (AVERAGE ACROSS WINDOW)\n');
fprintf('========================================\n');

% Storage: [participants × layers × conditions × windows]
windowed_RSA = zeros(num_participants, num_layers, num_conditions, num_windows);

for win_idx = 1:num_windows
    % Get timepoint indices for this window
    win_time_indices = window_indices{win_idx};

    % Average RSA values across timepoints in this window
    % timecourse_RSA: [34 × 49 × 4 × 175]
    windowed_RSA(:, :, :, win_idx) = mean(timecourse_RSA(:, :, :, win_time_indices), 4);

    if mod(win_idx, 20) == 0
        fprintf('  Processed %d/%d windows (%.1f%%)\n', win_idx, num_windows, 100*win_idx/num_windows);
    end
end

fprintf('Windowed RSA complete!\n');

% Parallel computing options
parallel_enabled = true; % set to false to disable parallel processing
use_gpu = true; % set to false to disable GPU acceleration
gpu_available = false;

if parallel_enabled
    try
        numCores = feature('numcores');
        fprintf('System has %d CPU cores available.\n', numCores);

        pool = gcp('nocreate');
        if isempty(pool)
            fprintf('Creating new parallel pool with %d workers...\n', numCores);
            parpool('local', numCores);
            fprintf('Parallel pool started with %d workers.\n', numCores);
        else
            % Check if existing pool has fewer workers than available cores
            if pool.NumWorkers < numCores
                fprintf('Existing pool has only %d workers (system has %d cores).\n', pool.NumWorkers, numCores);
                fprintf('Deleting existing pool and creating new one with all %d cores...\n', numCores);
                delete(pool);
                parpool('local', numCores);
                fprintf('New parallel pool started with %d workers.\n', numCores);
            else
                fprintf('Using existing parallel pool with %d workers.\n', pool.NumWorkers);
            end
        end
    catch ME
        warning('parallel:parpoolStartFailed','%s', ME.message);
        parallel_enabled = false;
    end
end

% Check GPU availability
if use_gpu
    try
        gpuDev = gpuDevice;
        gpu_available = true;
        fprintf('GPU detected: %s (Compute Capability %s)\n', gpuDev.Name, gpuDev.ComputeCapability);
        fprintf('GPU memory: %.2f GB available\n', gpuDev.AvailableMemory / 1e9);
    catch
        fprintf('GPU not available or not supported. Using CPU only.\n');
        gpu_available = false;
    end
end

%% ============================================================================
%  CLUSTER-BASED PERMUTATION TEST (TIME-ONLY ON WINDOWS)
%% ============================================================================

fprintf('\n========================================\n');
fprintf('STARTING CLUSTER-BASED PERMUTATION TEST\n');
fprintf('========================================\n');

cluster_results = struct();

for cond_idx = 1:num_conditions
    condition_name = conditions{cond_idx};
    fprintf('\n>>> Processing condition: %s\n', condition_name);

    % Extract RSA data for this condition: [participants × layers × windows]
    rsa_data = squeeze(windowed_RSA(:, :, cond_idx, :));

    df = num_participants - 1;

    %% STEP 1: Calculate observed t-statistics
    fprintf('  Step 1/5: Computing observed t-statistics...\n');

    mean_rsa = squeeze(mean(rsa_data, 1, 'omitnan'));  % [layers × windows]
    std_rsa = squeeze(std(rsa_data, 0, 1, 'omitnan'));
    n_valid = squeeze(sum(~isnan(rsa_data), 1));

    observed_tvals = mean_rsa ./ (std_rsa ./ sqrt(n_valid));
    observed_tvals(isnan(observed_tvals) | isinf(observed_tvals)) = 0;

    %% STEP 2: Threshold and identify clusters
    fprintf('  Step 2/5: Identifying TIME-ONLY clusters (p < %.3f)...\n', CLUSTER_ALPHA);

    observed_pvals = 1 - tcdf(observed_tvals, df);
    suprathreshold_mask = observed_pvals < CLUSTER_ALPHA;

    % Find time-only clusters (consecutive windows within each layer)
    observed_clusters = find_clusters_timeonly(suprathreshold_mask);

    % Calculate cluster size and mass (sum only POSITIVE t-values)
    for ci = 1:length(observed_clusters)
        cluster_pixels = observed_clusters(ci).pixels;
        cluster_tvals = observed_tvals(cluster_pixels);
        observed_clusters(ci).size = length(cluster_pixels);
        observed_clusters(ci).mass = sum(cluster_tvals(cluster_tvals > 0));  % Only positive
    end

    % Filter by minimum size
    if ~isempty(observed_clusters)
        cluster_sizes = [observed_clusters.size];
        valid_clusters = cluster_sizes >= MIN_CLUSTER_SIZE;
        observed_clusters = observed_clusters(valid_clusters);
    end

    fprintf('  Found %d clusters (after size filter >= %d windows)\n', ...
        length(observed_clusters), MIN_CLUSTER_SIZE);
    if ~isempty(observed_clusters)
        fprintf('  Largest cluster: %.2f t-sum, %d windows\n', ...
            max([observed_clusters.mass]), max([observed_clusters.size]));
    end

    %% STEP 3: Permutation loop
    fprintf('  Step 3/5: Running %d permutations...\n', NUM_PERMUTATIONS);

    null_max_cluster_mass = zeros(NUM_PERMUTATIONS, 1);

    tic;
    parfor perm = 1:NUM_PERMUTATIONS
        sign_flips = (rand(num_participants, 1) > 0.5) * 2 - 1;
        shuffled_data = rsa_data .* sign_flips;

        mean_shuffled = squeeze(mean(shuffled_data, 1, 'omitnan'));
        std_shuffled = squeeze(std(shuffled_data, 0, 1, 'omitnan'));
        n_valid_shuffled = squeeze(sum(~isnan(shuffled_data), 1));
        shuffled_tvals = mean_shuffled ./ (std_shuffled ./ sqrt(n_valid_shuffled));
        shuffled_tvals(isnan(shuffled_tvals) | isinf(shuffled_tvals)) = 0;

        shuffled_pvals = 1 - tcdf(shuffled_tvals, df);
        shuffled_mask = shuffled_pvals < CLUSTER_ALPHA;

        shuffled_clusters = find_clusters_timeonly(shuffled_mask);

        for ci = 1:length(shuffled_clusters)
            cluster_pixels = shuffled_clusters(ci).pixels;
            cluster_tvals = shuffled_tvals(cluster_pixels);
            shuffled_clusters(ci).size = length(cluster_pixels);
            shuffled_clusters(ci).mass = sum(cluster_tvals(cluster_tvals > 0));  % Only positive
        end

        if ~isempty(shuffled_clusters)
            cluster_sizes = [shuffled_clusters.size];
            valid_clusters = cluster_sizes >= MIN_CLUSTER_SIZE;
            shuffled_clusters = shuffled_clusters(valid_clusters);
        end

        if ~isempty(shuffled_clusters)
            null_max_cluster_mass(perm) = max([shuffled_clusters.mass]);
        else
            null_max_cluster_mass(perm) = 0;
        end

        if mod(perm, 1000) == 0
            fprintf('    Completed %d/%d permutations (%.1f%%)\n', perm, NUM_PERMUTATIONS, 100*perm/NUM_PERMUTATIONS);
        end
    end

    perm_time = toc;
    fprintf('  Permutation complete in %.1f seconds\n', perm_time);

    %% STEP 4: Calculate cluster-level p-values
    fprintf('  Step 4/5: Computing cluster-level p-values...\n');

    cluster_pvals = zeros(length(observed_clusters), 1);
    for ci = 1:length(observed_clusters)
        cluster_pvals(ci) = (sum(null_max_cluster_mass >= observed_clusters(ci).mass) + 1) / (NUM_PERMUTATIONS + 1);
        observed_clusters(ci).pval = cluster_pvals(ci);
    end

    significant_mask = cluster_pvals < CLUSTER_P_THRESHOLD;
    num_significant = sum(significant_mask);

    fprintf('  Significant clusters (p < %.3f): %d/%d\n', ...
        CLUSTER_P_THRESHOLD, num_significant, length(observed_clusters));

    %% STEP 5: Save results
    fprintf('  Step 5/5: Saving results...\n');

    cluster_results.(condition_name).observed_tvals = observed_tvals;
    cluster_results.(condition_name).observed_clusters = observed_clusters;
    cluster_results.(condition_name).null_distribution = null_max_cluster_mass;
    cluster_results.(condition_name).num_significant = num_significant;
    cluster_results.(condition_name).significant_indices = find(significant_mask);
    cluster_results.(condition_name).significant_mask = significant_mask;
end

%% Save comprehensive results
fprintf('\n========================================\n');
fprintf('SAVING RESULTS\n');
fprintf('========================================\n');

save(fullfile(result_dir, 'cluster_permutation_results_slidingwindow.mat'), ...
    'cluster_results', 'NUM_PERMUTATIONS', 'CLUSTER_ALPHA', 'CLUSTER_P_THRESHOLD', ...
    'MIN_CLUSTER_SIZE', 'conditions', 'window_centers', 'rsm_layers', ...
    'WINDOW_DURATION', 'WINDOW_SIZE', 'WINDOW_STEP', 'TIME_START', 'TIME_END');

% Create summary report
create_summary_report(cluster_results, result_dir, window_centers);

% Create visualization
create_combined_visualization(cluster_results, window_centers, rsm_layers, result_dir);

fprintf('Sliding window cluster-based permutation analysis complete!\n');
fprintf('Results saved to: %s\n', result_dir);

%% ============================================================================
%  HELPER FUNCTIONS
%% ============================================================================

function clusters = find_clusters_timeonly(binary_mask)
    % Find 1D clusters in TIME dimension only (each layer analyzed independently)

    [num_layers, num_windows] = size(binary_mask);
    clusters = [];
    cluster_id = 0;

    for layer_idx = 1:num_layers
        layer_mask = binary_mask(layer_idx, :);
        padded = [0, layer_mask, 0];
        transitions = diff(padded);
        starts = find(transitions == 1);
        ends = find(transitions == -1) - 1;

        for run_idx = 1:length(starts)
            cluster_id = cluster_id + 1;
            window_indices = starts(run_idx):ends(run_idx);
            cluster_pixels = sub2ind([num_layers, num_windows], ...
                repmat(layer_idx, 1, length(window_indices)), window_indices);

            clusters(cluster_id).pixels = cluster_pixels(:);
            clusters(cluster_id).id = cluster_id;
            clusters(cluster_id).layer = layer_idx;
            clusters(cluster_id).window_range = [starts(run_idx), ends(run_idx)];
        end
    end
end

function create_summary_report(cluster_results, save_dir, window_centers)
    % Create text summary of results

    fid = fopen(fullfile(save_dir, 'cluster_permutation_summary_slidingwindow.txt'), 'w');

    fprintf(fid, '=================================================================\n');
    fprintf(fid, 'CLUSTER-BASED PERMUTATION TEST SUMMARY (SLIDING WINDOW)\n');
    fprintf(fid, '=================================================================\n\n');
    fprintf(fid, 'Window approach: 12ms windows, 4ms step\n');
    fprintf(fid, 'Total windows: %d (covering %d-%d ms)\n', ...
        length(window_centers), min(window_centers), max(window_centers));
    fprintf(fid, 'Clustering: Time-only (each layer independent)\n\n');

    conditions = fieldnames(cluster_results);
    for ci = 1:length(conditions)
        condition = conditions{ci};
        results = cluster_results.(condition);

        fprintf(fid, 'Condition: %s\n', strrep(condition, '_', ' '));
        fprintf(fid, '-----------------------------------------------------------------\n');
        fprintf(fid, 'Total clusters found: %d\n', length(results.observed_clusters));
        fprintf(fid, 'Significant clusters: %d\n', results.num_significant);

        if results.num_significant > 0
            fprintf(fid, '\nSignificant cluster details:\n');
            for si = 1:length(results.significant_indices)
                idx = results.significant_indices(si);
                cluster = results.observed_clusters(idx);

                % Convert window indices to time range
                win_range = cluster.window_range;
                time_start = window_centers(win_range(1));
                time_end = window_centers(win_range(2));

                fprintf(fid, '  Cluster #%d (Layer %d): mass=%.2f, duration=%d windows (%.0f-%.0f ms), p=%.4f\n', ...
                    idx, cluster.layer, cluster.mass, cluster.size, time_start, time_end, cluster.pval);
            end
        end
        fprintf(fid, '\n');
    end

    fclose(fid);
end

function create_combined_visualization(cluster_results, window_centers, layers, save_dir)
    % Create 4-panel visualization

    conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
    titles = {'Good Attended', 'Bad Attended', 'Good Distracted', 'Bad Distracted'};

    fig = figure('Position', [100, 100, 2000, 1600], 'Color', 'white');

    for ci = 1:4
        subplot(2, 2, ci);

        condition = conditions{ci};
        if ~isfield(cluster_results, condition)
            continue;
        end

        results = cluster_results.(condition);
        tvals = results.observed_tvals;
        sig_mask = results.significant_mask;
        clusters = results.observed_clusters;

        imagesc(window_centers, 1:length(layers), tvals);
        colormap(jet);

        cb = colorbar;
        cb.Label.String = {'t-statistic', '(brain-CNN similarity)'};
        cb.Label.FontSize = 15;
        cb.FontSize = 14;

        title(titles{ci}, 'FontSize', 17, 'FontWeight', 'bold');
        xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
        ylabel('CNN Layer', 'FontSize', 16, 'FontWeight', 'bold');

        % Overlay significant clusters
        hold on;
        for cluster_idx = 1:length(clusters)
            if sig_mask(cluster_idx)
                layer_idx = clusters(cluster_idx).layer;
                win_range = clusters(cluster_idx).window_range;

                % Draw horizontal line
                plot(window_centers(win_range), [layer_idx layer_idx], 'k-', 'LineWidth', 3);
            end
        end
        hold off;

        set(gca, 'FontSize', 13);
    end

    % Adjust spacing between subplots - more conservative to avoid overlap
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

    sgtitle({'Sliding Window Cluster Permutation Test Results (All Conditions)', ...
             sprintf('12ms windows, 4ms step | Black lines = significant clusters (p < 0.05, 10,000 permutations)')}, ...
        'FontSize', 16, 'FontWeight', 'bold');

    % annotation('textbox', [0.02, 0.02, 0.3, 0.08], ...
    %     'String', {'Analysis Details (SLIDING WINDOW):', ...
    %                '• Window: 12ms (3 samples)', ...
    %                '• Step: 4ms (1-sample hop)', ...
    %                '• Permutations: 10,000', ...
    %                '• Cluster α: 0.05', ...
    %                '• Min cluster: 2 windows', ...
    %                '• Black lines: significant clusters'}, ...
    %     'FontSize', 10, 'BackgroundColor', 'white', ...
    %     'EdgeColor', 'black', 'LineWidth', 1.5, 'FitBoxToText', 'on');

    saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_slidingwindow.png'));
    % saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_slidingwindow.fig'));
    close(fig);

    fprintf('✓ Combined visualization saved\n');
end
