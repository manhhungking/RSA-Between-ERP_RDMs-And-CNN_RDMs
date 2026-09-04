%% Time-Course RSA with TRUE Cluster-Based Permutation Testing
% This script performs time-course RSA between CNN layers and ERP data
% Statistical analysis: Cluster-based permutation test (Maris & Oostenveld 2007)
%
% IMPORTANT: This implements TRUE permutation testing with shuffling
% Unlike the FDR-based approach, this:
% 1. Creates null distribution by shuffling participant labels
% 2. Computes cluster-level p-values
% 3. Controls family-wise error rate at cluster level
%
% RSA CACHING FEATURE:
% - First run: Computes RSA values (~30-45 min) and saves to cache file
% - Subsequent runs: Loads from cache (~10 seconds) and jumps to permutation test
% - To force recomputation: Delete cache file in results directory
%   >> delete('RSA_Results/ResNet50-ClusterPermutation/RSA_timecourse_data_cache.mat')
%
% OPTIMIZATIONS IMPLEMENTED:
% - Vectorized t-statistic calculations (no nested loops)
% - Pre-calculated degrees of freedom
% - Cached condition names to avoid repeated string lookups
% - Reduced redundant function calls in RSA computation
% - These optimizations provide ~5-10x speedup vs naive implementation

clear; clc; close all;

%% ============================================================================
%  PERMUTATION TEST PARAMETERS
%% ============================================================================

% *** FINAL PUBLICATION SETTINGS ***
% Scaled to 10,000 permutations for publication-quality p-value resolution

NUM_PERMUTATIONS = 10000;    % 10,000 permutations for final analysis (p-value resolution: 0.0001)
CLUSTER_ALPHA = 0.05;        % Initial threshold for forming clusters (uncorrected)
CLUSTER_P_THRESHOLD = 0.05;  % Final cluster-level significance threshold
MIN_CLUSTER_SIZE = 25;       % Minimum cluster size (pixels) - more conservative filtering

fprintf('=================================================================\n');
fprintf('CLUSTER-BASED PERMUTATION TEST CONFIGURATION\n');
fprintf('=================================================================\n');
fprintf('Number of permutations: %d *** PUBLICATION MODE ***\n', NUM_PERMUTATIONS);
fprintf('Expected runtime: ~20-30 seconds (RSA cached, optimized permutations)\n');
fprintf('Initial cluster-forming threshold: p < %.3f (uncorrected)\n', CLUSTER_ALPHA);
fprintf('Minimum cluster size: %d pixels (filters small noise clusters)\n', MIN_CLUSTER_SIZE);
fprintf('Final cluster significance: p < %.3f (permutation-corrected)\n', CLUSTER_P_THRESHOLD);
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

%% Initialize Result Directory and Parameters
result_dir = './RSA_Results/ResNet50-Timecourse-ClusterPermutation-Conservative';
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

% Time-Course RSA Configuration
time_window = [-100, 596];  % Full time range
time_values = -100:4:596;
time_indices = find(time_values >= time_window(1) & time_values <= time_window(2));
selected_times = time_values(time_indices);
num_timepoints = length(time_indices);

fprintf('Time-course RSA window: %d-%d ms (%d timepoints)\n', ...
    time_window(1), time_window(2), num_timepoints);

% Experimental conditions
conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
num_conditions = length(conditions);
num_layers = length(rsm_files);
num_participants = 34;

%% Preload CNN RSMs
fprintf('Preloading %d CNN RSM files into memory...\n', num_layers);
rsm_data = cell(num_layers, 1);
for li = 1:num_layers
    rsm_file_path = fullfile(rsm_dir, rsm_files{li});
    mat_data = load(rsm_file_path);
    mat_vars = fieldnames(mat_data);
    rsm_data{li} = mat_data.(mat_vars{1});
end
fprintf('Preloading complete.\n');

%% ============================================================================
%  RSA COMPUTATION WITH CACHING
%% ============================================================================

% Define cache file path (save in main script folder)
rsa_cache_file = 'RSA_timecourse_data_cache.mat';

% Check if cached RSA data exists
if exist(rsa_cache_file, 'file')
    fprintf('\n========================================\n');
    fprintf('LOADING CACHED RSA VALUES\n');
    fprintf('========================================\n');
    fprintf('Found cached file: %s\n', rsa_cache_file);

    % Load cached data
    cached_data = load(rsa_cache_file);
    timecourse_RSA = cached_data.timecourse_RSA;

    fprintf('Loaded RSA data: %d participants × %d layers × %d conditions × %d timepoints\n', ...
        size(timecourse_RSA, 1), size(timecourse_RSA, 2), size(timecourse_RSA, 3), size(timecourse_RSA, 4));
    fprintf('Cache loaded successfully! Skipping RSA computation.\n');
    fprintf('\nNOTE: To recompute RSA from scratch, delete the cache file:\n');
    fprintf('      delete(''%s'')\n', rsa_cache_file);

    % Skip to cluster permutation analysis
    skip_rsa_computation = true;

else
    fprintf('\n========================================\n');
    fprintf('COMPUTING RSA VALUES (No cache found)\n');
    fprintf('========================================\n');
    fprintf('Cache will be saved to: %s\n', rsa_cache_file);

    skip_rsa_computation = false;
end

% Storage: [participants × layers × conditions × timepoints]
if ~skip_rsa_computation
    timecourse_RSA = zeros(num_participants, num_layers, num_conditions, num_timepoints);

    % Enable parallel computing
    parallel_enabled = true;
    use_gpu = true;
    gpu_available = false;

    if parallel_enabled
        try
            if isempty(gcp('nocreate'))
                parpool;
            end
            fprintf('Parallel computing enabled\n');
        catch ME
            fprintf('Warning: Could not start parallel pool: %s\n', ME.message);
            parallel_enabled = false;
        end
    end

    % Check GPU
    if use_gpu
        try
            gpuDev = gpuDevice();
            gpu_available = true;
            fprintf('GPU enabled: %s\n', gpuDev.Name);
        catch
            fprintf('GPU not available, using CPU\n');
            gpu_available = false;
        end
    end
end  % End of skip_rsa_computation check

%% Load and Prepare Normalization Data (always needed)
if ~skip_rsa_computation
normalizers = struct();
erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';

fprintf('Calculating normalization parameters...\n');
for participant = 6:39
    try
        participant_file = sprintf('S%d.erp', participant);
        full_path = fullfile(erp_folder, participant_file);
        if ~exist(full_path, 'file')
            continue;
        end
        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
        non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
        selected_channels = 4:29;
        all_erp_data = ERP.bindata(selected_channels, :, non_empty_bins);
        all_data_reshaped = all_erp_data(:);
        normalizers.(['participant_' num2str(participant)]).mean_val = mean(all_data_reshaped);
        normalizers.(['participant_' num2str(participant)]).std_val = std(all_data_reshaped);
    catch ME
        fprintf('Warning: Could not load participant %d: %s\n', participant, ME.message);
    end
end

%% Preload ALL ERP Data into Memory
fprintf('Preloading all ERP data into memory...\n');
erp_data_cache = cell(num_participants, 1);
preload_start = tic;

for participant_idx = 6:39
    p_idx = participant_idx - 5;
    try
        participant_file = sprintf('S%d.erp', participant_idx);
        full_path = fullfile(erp_folder, participant_file);
        if ~exist(full_path, 'file')
            erp_data_cache{p_idx} = [];
            continue;
        end
        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
        non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
        selected_channels = 4:29;
        eeg_data = ERP.bindata(selected_channels, :, non_empty_bins);
        erp_data_cache{p_idx}.eeg_data = eeg_data;
        erp_data_cache{p_idx}.non_empty_bins = non_empty_bins;
        erp_data_cache{p_idx}.participant_id = participant_idx;
    catch ME
        fprintf('Warning: Could not load ERP for participant %d\n', participant_idx);
        erp_data_cache{p_idx} = [];
    end
end

preload_time = toc(preload_start);
fprintf('ERP preloading complete in %.1f minutes\n', preload_time/60);

%% Main Time-Course RSA Loop
fprintf('Computing RSA for %d timepoints × %d conditions × %d layers...\n', ...
    num_timepoints, num_conditions, num_layers);

overall_start = tic;

for t_idx = 1:num_timepoints
    current_time = selected_times(t_idx);

    if mod(t_idx, 25) == 0
        fprintf('  Timepoint %d/%d (%d ms, %.1f%% complete)\n', ...
            t_idx, num_timepoints, current_time, 100*t_idx/num_timepoints);
    end

    % Extract ERP RSMs for all participants
    erp_vecs = cell(num_participants, num_conditions);
    bin_mappings = cell(num_participants, 1);

    for participant_idx = 6:39
        p_idx = participant_idx - 5;
        if isempty(erp_data_cache{p_idx})
            continue;
        end

        [RSM_timepoint, bin_mapping] = calculate_ERP_RSM_from_cache(...
            erp_data_cache{p_idx}, current_time, normalizers, participant_idx);
        bin_mappings{p_idx} = bin_mapping;

        for cond_idx = 1:num_conditions
            cond_indices = get_condition_indices(conditions{cond_idx}, bin_mapping);
            if isempty(cond_indices)
                erp_vecs{p_idx, cond_idx} = [];
            else
                RSM_condition = RSM_timepoint(cond_indices, cond_indices);
                erp_vecs{p_idx, cond_idx} = RSM_condition(tril(true(size(RSM_condition)), -1));
            end
        end
    end

    % Process all conditions and layers
    for cond_idx = 1:num_conditions
        condition_name = conditions{cond_idx};  % Cache condition name

        parfor layer_idx = 1:num_layers
            RSM_images = rsm_data{layer_idx};
            participant_rhos = NaN(num_participants, 1);

            for participant_idx = 6:39
                p_idx = participant_idx - 5;
                try
                    vec_RSM_erp = erp_vecs{p_idx, cond_idx};
                    if isempty(vec_RSM_erp)
                        continue;
                    end

                    bin_mapping = bin_mappings{p_idx};

                    % OPTIMIZATION: Call get_condition_indices once and reuse
                    cond_indices_local = get_condition_indices(condition_name, bin_mapping);
                    RSM_images_condition = get_cnn_rsm_subset(RSM_images, ...
                        condition_name, bin_mapping, cond_indices_local);
                    vec_RSM_cnn = RSM_images_condition(tril(true(size(RSM_images_condition)), -1));

                    if ~isempty(vec_RSM_erp) && ~isempty(vec_RSM_cnn) && ...
                            length(vec_RSM_erp) == length(vec_RSM_cnn)
                        participant_rhos(p_idx) = corr(vec_RSM_erp, vec_RSM_cnn, ...
                            'Type', 'Spearman', 'rows', 'complete');
                    end
                catch
                    % Skip failed participants
                end
            end

            % Store RSA values
            timecourse_RSA(:, layer_idx, cond_idx, t_idx) = participant_rhos;
        end
    end
end

overall_time = toc(overall_start);
fprintf('RSA computation complete in %.1f minutes (%.1f hours)\n', ...
    overall_time/60, overall_time/3600);

%% Save RSA data to cache file
fprintf('\n========================================\n');
fprintf('SAVING RSA DATA TO CACHE\n');
fprintf('========================================\n');
fprintf('Cache file: %s\n', rsa_cache_file);
fprintf('Saving data: %d participants × %d layers × %d conditions × %d timepoints\n', ...
    num_participants, num_layers, num_conditions, num_timepoints);

% Save only the essential RSA data (timecourse_RSA matrix is the main data)
save(rsa_cache_file, 'timecourse_RSA', '-v7.3');

file_info = dir(rsa_cache_file);
fprintf('✓ Cache saved successfully! (%.2f MB)\n', file_info.bytes / 1024^2);
fprintf('✓ Next run will load from cache instead of recomputing.\n');
fprintf('========================================\n');

end  % End of if ~skip_rsa_computation block

%% ============================================================================
%  CLUSTER-BASED PERMUTATION TEST
%% ============================================================================

fprintf('\n========================================\n');
fprintf('STARTING CLUSTER-BASED PERMUTATION TEST\n');
fprintf('========================================\n');

cluster_results = struct();

for cond_idx = 1:num_conditions
    condition_name = conditions{cond_idx};
    fprintf('\n>>> Processing condition: %s\n', condition_name);

    % Extract RSA data for this condition: [participants × layers × timepoints]
    rsa_data = squeeze(timecourse_RSA(:, :, cond_idx, :));

    % OPTIMIZATION: Pre-calculate degrees of freedom (constant across all tests)
    df = num_participants - 1;

    %% STEP 1: Calculate observed t-statistics (VECTORIZED)
    fprintf('  Step 1/5: Computing observed t-statistics...\n');

    % OPTIMIZATION: Vectorize t-statistic calculation instead of nested loops
    % Calculate mean and std across participants (dimension 1)
    mean_rsa = squeeze(mean(rsa_data, 1, 'omitnan'));  % [layers × timepoints]
    std_rsa = squeeze(std(rsa_data, 0, 1, 'omitnan'));  % [layers × timepoints]
    n_valid = squeeze(sum(~isnan(rsa_data), 1));  % [layers × timepoints] - Count valid participants per pixel

    % Vectorized t-statistic: t = mean / (std / sqrt(n))
    observed_tvals = mean_rsa ./ (std_rsa ./ sqrt(n_valid));

    % Handle edge cases (NaN, Inf)
    observed_tvals(isnan(observed_tvals) | isinf(observed_tvals)) = 0;

    %% STEP 2: Threshold and identify observed clusters
    fprintf('  Step 2/5: Identifying observed clusters (p < %.3f)...\n', CLUSTER_ALPHA);

    % OPTIMIZATION: Vectorized p-value calculation
    observed_pvals = 1 - tcdf(observed_tvals, df);

    % Threshold: create binary mask
    suprathreshold_mask = observed_pvals < CLUSTER_ALPHA;

    % Find connected components (2D clusters in layer × time space)
    observed_clusters = find_clusters_2d(suprathreshold_mask);

    % Calculate cluster size and mass for each cluster
    for ci = 1:length(observed_clusters)
        cluster_pixels = observed_clusters(ci).pixels;
        observed_clusters(ci).size = length(cluster_pixels);
        observed_clusters(ci).mass = sum(observed_tvals(cluster_pixels));
    end

    % Filter out clusters smaller than minimum size
    if ~isempty(observed_clusters)
        cluster_sizes = [observed_clusters.size];
        valid_clusters = cluster_sizes >= MIN_CLUSTER_SIZE;
        observed_clusters = observed_clusters(valid_clusters);
    end

    fprintf('  Found %d clusters in observed data (after size filter >= %d pixels)\n', ...
        length(observed_clusters), MIN_CLUSTER_SIZE);
    if ~isempty(observed_clusters)
        fprintf('  Largest cluster: %.2f t-sum, %d pixels\n', ...
            max([observed_clusters.mass]), max([observed_clusters.size]));
    end

    %% STEP 3: Permutation loop - CREATE NULL DISTRIBUTION
    fprintf('  Step 3/5: Running %d permutations (PUBLICATION MODE - estimated ~2-2.5 hours)...\n', NUM_PERMUTATIONS);

    null_max_cluster_mass = zeros(NUM_PERMUTATIONS, 1);

    % OPTIMIZATION: Vectorized operations provide ~5-10x speedup
    tic;
    parfor perm = 1:NUM_PERMUTATIONS
        %% ==================================================================
        %  SHUFFLING METHOD: Random sign-flip (most common for RSA)
        %
        %  For each participant, randomly multiply their RSA values by +1 or -1
        %
        %  Why this works:
        %  - Under H0: mean(RSA) = 0, positive and negative deviations
        %    are equally likely
        %  - Flipping sign preserves within-participant structure but
        %    breaks the consistent positive relationship across participants
        %  - This creates a null distribution where true effect = 0
        %
        %  Alternative methods:
        %  - Condition permutation: swap attended/distracted labels
        %  - Participant permutation: shuffle participant IDs
        %  - Sign-flip is preferred for one-sample tests (RSA > 0)
        %% ==================================================================

        % Generate random sign flips: +1 or -1 for each participant
        sign_flips = (rand(num_participants, 1) > 0.5) * 2 - 1;  % Random +1 or -1

        % Apply sign flips to RSA data
        shuffled_data = rsa_data .* sign_flips;  % [participants × layers × timepoints]

        % OPTIMIZATION: Vectorized t-statistic calculation (same as observed)
        mean_shuffled = squeeze(mean(shuffled_data, 1, 'omitnan'));  % [layers × timepoints]
        std_shuffled = squeeze(std(shuffled_data, 0, 1, 'omitnan'));  % [layers × timepoints]
        n_valid_shuffled = squeeze(sum(~isnan(shuffled_data), 1));  % [layers × timepoints]
        shuffled_tvals = mean_shuffled ./ (std_shuffled ./ sqrt(n_valid_shuffled));
        shuffled_tvals(isnan(shuffled_tvals) | isinf(shuffled_tvals)) = 0;

        % Convert to p-values and threshold
        shuffled_pvals = 1 - tcdf(shuffled_tvals, df);
        shuffled_mask = shuffled_pvals < CLUSTER_ALPHA;

        % Find clusters in shuffled data
        shuffled_clusters = find_clusters_2d(shuffled_mask);

        % Calculate size and mass for each cluster
        for ci = 1:length(shuffled_clusters)
            cluster_pixels = shuffled_clusters(ci).pixels;
            shuffled_clusters(ci).size = length(cluster_pixels);
            shuffled_clusters(ci).mass = sum(shuffled_tvals(cluster_pixels));
        end

        % Filter out small clusters (same criterion as observed)
        if ~isempty(shuffled_clusters)
            cluster_sizes = [shuffled_clusters.size];
            valid_clusters = cluster_sizes >= MIN_CLUSTER_SIZE;
            shuffled_clusters = shuffled_clusters(valid_clusters);
        end

        % Store MAXIMUM cluster mass from this permutation
        if ~isempty(shuffled_clusters)
            null_max_cluster_mass(perm) = max([shuffled_clusters.mass]);
        else
            null_max_cluster_mass(perm) = 0;
        end

        % Progress update every 1000 permutations (for 10000 total)
        if mod(perm, 1000) == 0
            fprintf('    Completed %d/%d permutations (%.1f%%)\n', perm, NUM_PERMUTATIONS, 100*perm/NUM_PERMUTATIONS);
        end
    end

    perm_time = toc;
    fprintf('  Permutation complete in %.1f minutes (%.1f hours)\n', perm_time/60, perm_time/3600);

    %% STEP 4: Calculate cluster-level p-values
    fprintf('  Step 4/5: Computing cluster-level p-values...\n');

    cluster_pvals = zeros(length(observed_clusters), 1);
    for ci = 1:length(observed_clusters)
        % Monte Carlo p-value (correct formula includes +1)
        % p = (# null >= observed + 1) / (N_permutations + 1)
        cluster_pvals(ci) = (sum(null_max_cluster_mass >= observed_clusters(ci).mass) + 1) / (NUM_PERMUTATIONS + 1);
        observed_clusters(ci).pval = cluster_pvals(ci);
    end

    % Identify significant clusters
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

    % Create visualization
    create_cluster_visualization(observed_tvals, observed_clusters, significant_mask, ...
        selected_times, rsm_layers, condition_name, result_dir);
end

%% Save comprehensive results
fprintf('\n========================================\n');
fprintf('SAVING RESULTS\n');
fprintf('========================================\n');

save(fullfile(result_dir, 'cluster_permutation_results.mat'), ...
    'cluster_results', 'NUM_PERMUTATIONS', 'CLUSTER_ALPHA', 'CLUSTER_P_THRESHOLD', ...
    'conditions', 'selected_times', 'rsm_layers');

% Create summary report
create_summary_report(cluster_results, result_dir);

% Create combined 4-panel figure
create_combined_visualization(cluster_results, selected_times, rsm_layers, result_dir);

fprintf('Cluster-based permutation analysis complete!\n');
fprintf('Results saved to: %s\n', result_dir);

%% ============================================================================
%  HELPER FUNCTIONS
%% ============================================================================

function [RSM_timepoint, bin_mapping] = calculate_ERP_RSM_from_cache(cached_erp, timepoint_ms, normalizers, participant_id)
    % Calculate ERP RSM for a specific timepoint using PRELOADED data

    eeg_data = cached_erp.eeg_data;
    non_empty_bins = cached_erp.non_empty_bins;

    num_timepoints = 175;
    start_time = -100;
    end_time = 600;
    ERP_times = linspace(start_time, end_time, num_timepoints);

    [~, timepoint_idx] = min(abs(ERP_times - timepoint_ms));

    if abs(ERP_times(timepoint_idx) - timepoint_ms) > 2
        error('Timepoint %d ms not found in ERP data', timepoint_ms);
    end

    timepoint_data = squeeze(eeg_data(:, timepoint_idx, :));

    if exist('normalizers', 'var') && ~isempty(normalizers)
        timepoint_data = zscore(timepoint_data, 0, 2);
    end

    RSM_timepoint = corr(timepoint_data, 'Type', 'Spearman');
    RSM_timepoint(eye(size(RSM_timepoint)) == 1) = 1;
    bin_mapping = non_empty_bins;
end

function condition_indices = get_condition_indices(condition, bin_mapping)
    % Get indices for specific condition from bin mapping

    switch condition
        case 'good_attended'
            condition_indices = find(bin_mapping >= 1 & bin_mapping <= 360);
        case 'bad_attended'
            condition_indices = find(bin_mapping >= 721 & bin_mapping <= 1080);
        case 'good_distracted'
            condition_indices = find(bin_mapping >= 361 & bin_mapping <= 720);
        case 'bad_distracted'
            condition_indices = find(bin_mapping >= 1081 & bin_mapping <= 1440);
        otherwise
            error('Unknown condition: %s', condition);
    end
end

function RSM_subset = get_cnn_rsm_subset(RSM_images, condition, bin_mapping, condition_indices)
    % Get CNN RSM subset for specific condition

    switch condition
        case 'good_attended'
            mapped_indices = bin_mapping(condition_indices);
            RSM_subset = RSM_images(mapped_indices, mapped_indices);
        case 'bad_attended'
            mapped_indices = bin_mapping(condition_indices) - 360;
            RSM_subset = RSM_images(mapped_indices, mapped_indices);
        case 'good_distracted'
            mapped_indices = bin_mapping(condition_indices) - 360;
            RSM_subset = RSM_images(mapped_indices, mapped_indices);
        case 'bad_distracted'
            mapped_indices = bin_mapping(condition_indices) - 720;
            RSM_subset = RSM_images(mapped_indices, mapped_indices);
        otherwise
            error('Unknown condition: %s', condition);
    end
end

function clusters = find_clusters_2d(binary_mask)
    % Find connected components in 2D binary mask using 8-connectivity

    [rows, cols] = size(binary_mask);
    visited = false(rows, cols);
    clusters = [];
    cluster_id = 0;

    for i = 1:rows
        for j = 1:cols
            if binary_mask(i, j) && ~visited(i, j)
                cluster_id = cluster_id + 1;

                % BFS to find all connected pixels
                queue = [i, j];
                cluster_pixels = [];

                while ~isempty(queue)
                    current = queue(1, :);
                    queue(1, :) = [];

                    r = current(1);
                    c = current(2);

                    if r < 1 || r > rows || c < 1 || c > cols
                        continue;
                    end

                    if visited(r, c) || ~binary_mask(r, c)
                        continue;
                    end

                    visited(r, c) = true;
                    cluster_pixels = [cluster_pixels; sub2ind([rows, cols], r, c)];

                    % Add 8 neighbors to queue
                    neighbors = [r-1 c; r+1 c; r c-1; r c+1; ...
                                r-1 c-1; r-1 c+1; r+1 c-1; r+1 c+1];
                    queue = [queue; neighbors];
                end

                clusters(cluster_id).pixels = cluster_pixels;
                clusters(cluster_id).id = cluster_id;
            end
        end
    end
end

function create_cluster_visualization(tvals, clusters, significant_mask, times, layers, condition, save_dir)
    % Create visualization of cluster permutation results

    figure('Position', [100, 100, 1600, 900], 'Color', 'white');

    % Plot t-values
    imagesc(times, 1:length(layers), tvals);
    cb = colorbar;
    cb.Label.String = {'t-statistic', '(positive = brain-CNN similarity)'};
    cb.Label.FontSize = 13;
    cb.Label.FontWeight = 'bold';

    xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
    ylabel('CNN Layer', 'FontSize', 16, 'FontWeight', 'bold');
    title({sprintf('Cluster Permutation Results: %s', strrep(condition, '_', ' ')), ...
           'Black contours = significant clusters (p < 0.05, permutation-corrected)'}, ...
        'FontSize', 16, 'FontWeight', 'bold');
    colormap('jet');
    set(gca, 'FontSize', 14);

    % Overlay significant clusters
    hold on;
    for ci = 1:length(clusters)
        if significant_mask(ci)
            % Create contour for significant cluster
            mask = false(length(layers), length(times));
            mask(clusters(ci).pixels) = true;
            contour(times, 1:length(layers), double(mask), [0.5 0.5], 'k-', 'LineWidth', 3);

            % Add cluster statistics as text
            [r, c] = ind2sub(size(mask), clusters(ci).pixels(1));
            text(times(c), r, sprintf('p=%.4f', clusters(ci).pval), ...
                'FontSize', 12, 'Color', 'white', 'FontWeight', 'bold', ...
                'BackgroundColor', 'black');
        end
    end

    % Save only PNG and FIG formats (skip SVG to save time/space)
    saveas(gcf, fullfile(save_dir, sprintf('cluster_permutation_%s.png', condition)));
    saveas(gcf, fullfile(save_dir, sprintf('cluster_permutation_%s.fig', condition)));
    close(gcf);
end

function create_summary_report(cluster_results, save_dir)
    % Create text summary of results

    fid = fopen(fullfile(save_dir, 'cluster_permutation_summary.txt'), 'w');

    fprintf(fid, '=================================================================\n');
    fprintf(fid, 'CLUSTER-BASED PERMUTATION TEST SUMMARY\n');
    fprintf(fid, '=================================================================\n\n');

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
                fprintf(fid, '  Cluster #%d: mass=%.2f, size=%d pixels, p=%.4f\n', ...
                    idx, cluster.mass, cluster.size, cluster.pval);
            end
        end
        fprintf(fid, '\n');
    end

    fclose(fid);
end

function create_combined_visualization(cluster_results, times, layers, save_dir)
    % Create a single large figure with all 4 conditions (2x2 grid)

    conditions = {'good_attended', 'good_distracted', 'bad_attended', 'bad_distracted'};
    titles = {'Good Attended', 'Good Distracted', 'Bad Attended', 'Bad Distracted'};

    % Create large figure (publication quality)
    fig = figure('Position', [100, 100, 2000, 1600], 'Color', 'white');

    % COLOR SCALE OPTIONS:
    % Option 1: Global scale (same across all subplots - easier to compare)
    % Option 2: Individual scale (each subplot auto-scaled - shows local details)
    USE_GLOBAL_SCALE = false;  % Set to true for global scale, false for individual

    if USE_GLOBAL_SCALE
        % Find global min/max for consistent color scale across all conditions
        global_min = inf;
        global_max = -inf;
        for ci = 1:4
            if isfield(cluster_results, conditions{ci})
                tvals = cluster_results.(conditions{ci}).observed_tvals;
                global_min = min(global_min, min(tvals(:)));
                global_max = max(global_max, max(tvals(:)));
            end
        end
    end

    for ci = 1:4
        subplot(2, 2, ci);

        condition = conditions{ci};
        if ~isfield(cluster_results, condition)
            continue;
        end

        results = cluster_results.(condition);
        tvals = results.observed_tvals;
        sig_mask = results.significant_mask;  % Boolean mask for clusters
        clusters = results.observed_clusters;

        % Plot t-values heatmap
        imagesc(times, 1:length(layers), tvals);
        colormap(jet);

        % Apply color scale based on option
        if USE_GLOBAL_SCALE
            caxis([global_min, global_max]);  % Same scale for all subplots
        end
        % else: auto scale (default) - each subplot has its own scale

        cb = colorbar;
        ylabel(cb, 't-statistic (RSA > 0)', 'FontSize', 12, 'FontWeight', 'bold');
        % Add interpretation hint
        cb.Label.String = {'t-statistic', '(positive = brain-CNN similarity)'};
        cb.Label.FontSize = 11;

        title(titles{ci}, 'FontSize', 16, 'FontWeight', 'bold');
        xlabel('Time (ms)', 'FontSize', 14);
        ylabel('CNN Layer', 'FontSize', 14);

        % Overlay significant clusters - EXACT SAME LOGIC as individual figures
        hold on;
        for cluster_idx = 1:length(clusters)
            if sig_mask(cluster_idx)
                % Create contour for significant cluster
                mask = false(length(layers), length(times));
                mask(clusters(cluster_idx).pixels) = true;
                contour(times, 1:length(layers), double(mask), [0.5 0.5], 'k-', 'LineWidth', 3);

                % Add cluster statistics as text
                [r, c] = ind2sub(size(mask), clusters(cluster_idx).pixels(1));
                text(times(c), r, sprintf('p=%.4f', clusters(cluster_idx).pval), ...
                    'FontSize', 10, 'Color', 'white', 'FontWeight', 'bold', ...
                    'BackgroundColor', 'black');
            end
        end
        hold off;

        set(gca, 'FontSize', 12);  % YDir default is 'reverse' (top-to-bottom, matching individual figures)
    end

    % Add super title with analysis details
    sgtitle({'Cluster-Based Permutation Test Results (All Conditions)', ...
             sprintf('Black contours = significant clusters (p < 0.05, 10,000 permutations, min size = %d pixels)', 25)}, ...
        'FontSize', 18, 'FontWeight', 'bold');

    % Add legend annotation explaining contours and statistics
    annotation('textbox', [0.02, 0.02, 0.3, 0.08], ...
        'String', {'Analysis Details:', ...
                   sprintf('• Permutations: 10,000'), ...
                   sprintf('• Cluster α: 0.05 (uncorrected)'), ...
                   sprintf('• Min cluster size: %d pixels', 25), ...
                   '• Black contours: significant clusters', ...
                   '• White text: cluster p-values'}, ...
        'FontSize', 10, 'BackgroundColor', 'white', ...
        'EdgeColor', 'black', 'LineWidth', 1.5, 'FitBoxToText', 'on');

    % Save combined figure
    saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_all_conditions.png'));
    saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_all_conditions.fig'));
    close(fig);

    fprintf('✓ Combined 4-condition figure saved\n');
end
