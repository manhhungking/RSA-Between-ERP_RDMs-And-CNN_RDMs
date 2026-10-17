%% Time-Course RSA Analysis for ResNet50-ImageNet
% This script performs time-course RSA between CNN layers and ERP data
% Time window: ALL time points from -100ms to 596ms with 4ms resolution
% Statistical analysis: FDR correction (Benjamini-Yekutieli)
% NOTE: For true cluster-based permutation testing, use the dedicated scripts:
%   - Timecourse_RSA_ResNet50_ClusterPermutation_TimeOnly.m
%   - Timecourse_RSA_ResNet50_ClusterPermutation_SlidingWindow.m

clear; clc; close all;

%% Initialize EEGLAB and ERPLAB
fprintf('Initializing EEGLAB and ERPLAB...\n');

% Check if EEGLAB is available
if exist('eeglab', 'file') == 2
    % Start EEGLAB without GUI (this also initializes ERPLAB if installed)
    fprintf('Starting EEGLAB...\n');
    eeglab;

    % Check if ERPLAB is available after EEGLAB initialization
    if exist('pop_loaderp', 'file') ~= 2
        error('ERPLAB is not properly installed or not in MATLAB path. Please install ERPLAB and restart MATLAB.');
    end

    fprintf('EEGLAB and ERPLAB successfully initialized.\n');
else
    error('EEGLAB is not found in MATLAB path. Please install EEGLAB and add it to the path.');
end

%% Configuration
rdm_dir = 'D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA\RDM_files\ResNet50-ImageNet';

% ResNet50 layer files (49 layers)
rdm_files = [
    "conv1.mat"
    "layer1_0_conv1.mat"
    "layer1_0_conv2.mat"
    "layer1_0_conv3.mat"
    "layer1_1_conv1.mat"
    "layer1_1_conv2.mat"
    "layer1_1_conv3.mat"
    "layer1_2_conv1.mat"
    "layer1_2_conv2.mat"
    "layer1_2_conv3.mat"
    "layer2_0_conv1.mat"
    "layer2_0_conv2.mat"
    "layer2_0_conv3.mat"
    "layer2_1_conv1.mat"
    "layer2_1_conv2.mat"
    "layer2_1_conv3.mat"
    "layer2_2_conv1.mat"
    "layer2_2_conv2.mat"
    "layer2_2_conv3.mat"
    "layer2_3_conv1.mat"
    "layer2_3_conv2.mat"
    "layer2_3_conv3.mat"
    "layer3_0_conv1.mat"
    "layer3_0_conv2.mat"
    "layer3_0_conv3.mat"
    "layer3_1_conv1.mat"
    "layer3_1_conv2.mat"
    "layer3_1_conv3.mat"
    "layer3_2_conv1.mat"
    "layer3_2_conv2.mat"
    "layer3_2_conv3.mat"
    "layer3_3_conv1.mat"
    "layer3_3_conv2.mat"
    "layer3_3_conv3.mat"
    "layer3_4_conv1.mat"
    "layer3_4_conv2.mat"
    "layer3_4_conv3.mat"
    "layer3_5_conv1.mat"
    "layer3_5_conv2.mat"
    "layer3_5_conv3.mat"
    "layer4_0_conv1.mat"
    "layer4_0_conv2.mat"
    "layer4_0_conv3.mat"
    "layer4_1_conv1.mat"
    "layer4_1_conv2.mat"
    "layer4_1_conv3.mat"
    "layer4_2_conv1.mat"
    "layer4_2_conv2.mat"
    "layer4_2_conv3.mat"
];

rdm_layers = [
    "conv1"
    "layer1_0_conv1"
    "layer1_0_conv2"
    "layer1_0_conv3"
    "layer1_1_conv1"
    "layer1_1_conv2"
    "layer1_1_conv3"
    "layer1_2_conv1"
    "layer1_2_conv2"
    "layer1_2_conv3"
    "layer2_0_conv1"
    "layer2_0_conv2"
    "layer2_0_conv3"
    "layer2_1_conv1"
    "layer2_1_conv2"
    "layer2_1_conv3"
    "layer2_2_conv1"
    "layer2_2_conv2"
    "layer2_2_conv3"
    "layer2_3_conv1"
    "layer2_3_conv2"
    "layer2_3_conv3"
    "layer3_0_conv1"
    "layer3_0_conv2"
    "layer3_0_conv3"
    "layer3_1_conv1"
    "layer3_1_conv2"
    "layer3_1_conv3"
    "layer3_2_conv1"
    "layer3_2_conv2"
    "layer3_2_conv3"
    "layer3_3_conv1"
    "layer3_3_conv2"
    "layer3_3_conv3"
    "layer3_4_conv1"
    "layer3_4_conv2"
    "layer3_4_conv3"
    "layer3_5_conv1"
    "layer3_5_conv2"
    "layer3_5_conv3"
    "layer4_0_conv1"
    "layer4_0_conv2"
    "layer4_0_conv3"
    "layer4_1_conv1"
    "layer4_1_conv2"
    "layer4_1_conv3"
    "layer4_2_conv1"
    "layer4_2_conv2"
    "layer4_2_conv3"
];

%% Initialize Result Directory and Parameters
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
result_dir = fullfile(repo_dir, 'RSA_Outputs', 'ResNet50-ImageNet', 'ResNet50-Timecourse-AllTimePoints');
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

% Time-Course RSA Configuration
time_window = [-100, 596];  % All time points from baseline to end
time_values = -100:4:596;  % ERP time axis (175 timepoints)
time_indices = find(time_values >= time_window(1) & time_values <= time_window(2));
selected_times = time_values(time_indices);
num_timepoints = length(time_indices);

fprintf('Time-course RSA window: %d-%d ms (%d timepoints)\n', ...
    time_window(1), time_window(2), num_timepoints);
fprintf('ResNet50-ImageNet Analysis\n');

% Experimental conditions
conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
num_conditions = length(conditions);
num_layers = length(rdm_files);
num_participants = 34; % participants 6-39

%% Preload all CNN RDMs into memory (to avoid repeated disk I/O)
fprintf('Preloading %d CNN RDM files into memory...\n', num_layers);
rdm_data = cell(num_layers,1);
for li = 1:num_layers
    rdm_file_path = fullfile(rdm_dir, rdm_files{li});
    mat_data = load(rdm_file_path);
    mat_vars = fieldnames(mat_data);
    if isempty(mat_vars)
        error('No variable found in %s', rdm_files{li});
    end
    rdm_data{li} = mat_data.(mat_vars{1}); % CNN RDM is stored directly.
    rdm_data{li}(eye(size(rdm_data{li})) == 1) = 0;
end
fprintf('Preloading complete.\n');

%% Initialize Storage Arrays
% Dimensions: [participants × layers × conditions × timepoints]
timecourse_RSA = zeros(num_participants, num_layers, num_conditions, num_timepoints);
timecourse_pvals = ones(num_participants, num_layers, num_conditions, num_timepoints);

% Check if RSA cache already exists
rsa_cache_file = fullfile(repo_dir, 'RSA_Outputs', 'cache', ...
    'RSA_timecourse_data_cache_resnet50_imagenet_rdm.mat');
if ~exist(fileparts(rsa_cache_file), 'dir'), mkdir(fileparts(rsa_cache_file)); end
skip_rsa_computation = false;

if exist(rsa_cache_file, 'file')
    fprintf('\n========================================\n');
    fprintf('RSA CACHE FOUND! (ImageNet)\n');
    fprintf('Cache file: %s\n', rsa_cache_file);
    fprintf('========================================\n');

    if usejava('desktop')
        user_choice = input('RSA cache exists. Load from cache? (y/n): ', 's');
    else
        user_choice = 'y';
        fprintf('Non-interactive MATLAB session: loading the existing cache.\n');
    end
    if strcmpi(user_choice, 'y')
        fprintf('Loading RSA data from cache...\n');
        cache_load_start = tic;
        cached_data = load(rsa_cache_file);
        timecourse_RSA = cached_data.timecourse_RSA;
        fprintf('Cache loaded in %.1f seconds!\n', toc(cache_load_start));
        fprintf('Skipping RSA computation - using cached data.\n');
        fprintf('========================================\n\n');
        skip_rsa_computation = true;
    else
        fprintf('Recomputing RSA from scratch...\n');
        fprintf('========================================\n\n');
    end
end

% Results table for detailed statistics
ttest_results = table('Size', [0 13], ...
    'VariableTypes', {'string', 'double', 'string', 'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'Layer', 'LayerNumber', 'Condition', 'Timepoint_ms', 'Participant', 'tValue', 'pValue', 'Significant', 'MeanRhoValue', 'ClusterStart', 'ClusterEnd', 'pValue_FDR', 'Significant_FDR'});

% Parallel computing options
parallel_enabled = true;
use_gpu = true;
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

%% Load and Prepare Normalization Data
if ~skip_rsa_computation
normalizers = struct();
erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';

fprintf('Calculating normalization parameters for all participants...\n');
for participant = 6:39
    try
        participant_file = sprintf('S%d.erp', participant);

        full_path = fullfile(erp_folder, participant_file);
        if ~exist(full_path, 'file')
            fprintf('Warning: ERP file not found for participant %d: %s\n', participant, full_path);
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
        fprintf('Warning: Could not load data for participant %d: %s\n', participant, ME.message);
    end
end

fprintf('Normalization parameters calculated for all participants.\n');
end

%% Preload ALL ERP Data into Memory
if ~skip_rsa_computation
fprintf('\n========================================\n');
fprintf('PRELOADING ALL ERP DATA INTO MEMORY...\n');
fprintf('Loading 34 participants × 175 timepoints × all bins\n');
fprintf('========================================\n');

erp_data_cache = cell(num_participants, 1);
preload_start = tic;

for participant_idx = 6:39
    p_idx = participant_idx - 5;
    try
        participant_file = sprintf('S%d.erp', participant_idx);
        full_path = fullfile(erp_folder, participant_file);

        if ~exist(full_path, 'file')
            fprintf('  Warning: ERP file not found for participant %d\n', participant_idx);
            erp_data_cache{p_idx} = [];
            continue;
        end

        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
        non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
        selected_channels = 4:29;
        eeg_data = ERP.bindata(selected_channels, :, non_empty_bins);

        erp_data_cache{p_idx}.eeg_data = eeg_data;
        erp_data_cache{p_idx}.erp_times = double(ERP.times(:)');
        erp_data_cache{p_idx}.non_empty_bins = non_empty_bins;
        erp_data_cache{p_idx}.participant_id = participant_idx;

        if mod(p_idx, 10) == 0
            fprintf('  Loaded %d/%d participants...\n', p_idx, num_participants);
        end

    catch ME
        fprintf('  Warning: Could not load ERP for participant %d: %s\n', participant_idx, ME.message);
        erp_data_cache{p_idx} = [];
    end
end

preload_time = toc(preload_start);
fprintf('ERP preloading complete in %.1f seconds (%.1f minutes)\n', preload_time, preload_time/60);
fprintf('All ERP data now in memory - no more disk I/O needed!\n');
fprintf('========================================\n\n');
end

%% Main Time-Course RSA Loop
if ~skip_rsa_computation
fprintf('Starting time-course RSA analysis...\n');
fprintf('Total work: %d timepoints × %d conditions × %d layers = %d computations\n', ...
    num_timepoints, num_conditions, num_layers, num_timepoints * num_conditions * num_layers);
fprintf('========================================\n');

overall_start = tic;
timepoint_times = [];

for t_idx = 1:num_timepoints
    current_time = selected_times(t_idx);
    timepoint_start = tic;

    progress_pct = (t_idx / num_timepoints) * 100;

    if t_idx > 2
        avg_time_per_timepoint = mean(timepoint_times);
        remaining_timepoints = num_timepoints - t_idx;
        estimated_remaining_sec = remaining_timepoints * avg_time_per_timepoint;
        fprintf('\n[Timepoint %d/%d] %d ms (%.1f%% complete, ETA: %.1f min)\n', ...
            t_idx, num_timepoints, current_time, progress_pct, estimated_remaining_sec/60);
    else
        fprintf('\n[Timepoint %d/%d] %d ms (%.1f%% complete, calculating ETA...)\n', ...
            t_idx, num_timepoints, current_time, progress_pct);
    end

    fprintf('  - Extracting ERP RDMs from preloaded data for 34 participants...\n');
    erp_vecs = cell(num_participants, num_conditions);
    bin_mappings = cell(num_participants,1);

    for participant_idx = 6:39
        p_idx = participant_idx - 5;
        try
            if isempty(erp_data_cache{p_idx})
                continue;
            end

            [RDM_timepoint, bin_mapping] = calculate_ERP_RDM_from_cache(...
                erp_data_cache{p_idx}, current_time, normalizers, participant_idx);
            bin_mappings{p_idx} = bin_mapping;

            for cond_idx = 1:num_conditions
                cond_indices = get_condition_indices(conditions{cond_idx}, bin_mapping);
                if isempty(cond_indices)
                    erp_vecs{p_idx, cond_idx} = [];
                else
                    RDM_condition = RDM_timepoint(cond_indices, cond_indices);
                    erp_vecs{p_idx, cond_idx} = RDM_condition(tril(true(size(RDM_condition)), -1));
                end
            end
        catch ME
            fprintf('    Warning: Failed for participant %d: %s\n', participant_idx, ME.message);
            continue;
        end
    end

    % Process all conditions and layers
    for cond_idx = 1:num_conditions
        condition_name = conditions{cond_idx};

        fprintf('  - Processing condition %d/%d: %s\n', cond_idx, num_conditions, condition_name);

        parfor layer_idx = 1:num_layers
            RDM_images = rdm_data{layer_idx};
            participant_rhos = NaN(num_participants, 1);

            for participant_idx = 6:39
                p_idx = participant_idx - 5;
                try
                    vec_RDM_erp = erp_vecs{p_idx, cond_idx};
                    if isempty(vec_RDM_erp)
                        continue;
                    end

                    bin_mapping = bin_mappings{p_idx};
                    cond_indices_local = get_condition_indices(condition_name, bin_mapping);
                    RDM_images_condition = get_cnn_rdm_subset(RDM_images, ...
                        condition_name, bin_mapping, cond_indices_local);
                    vec_RDM_cnn = RDM_images_condition(tril(true(size(RDM_images_condition)), -1));

                    if ~isempty(vec_RDM_erp) && ~isempty(vec_RDM_cnn) && ...
                            length(vec_RDM_erp) == length(vec_RDM_cnn)
                        participant_rhos(p_idx) = corr(vec_RDM_erp, vec_RDM_cnn, ...
                            'Type', 'Spearman', 'rows', 'complete');
                    end
                catch
                    % Skip failed participants
                end
            end

            % Store RSA values
            timecourse_RSA(:, layer_idx, cond_idx, t_idx) = participant_rhos;
        end

        % Calculate t-test for each layer
        for layer_idx = 1:num_layers
            participant_rhos = timecourse_RSA(:, layer_idx, cond_idx, t_idx);
            valid_participants = ~isnan(participant_rhos);

            if sum(valid_participants) >= 3
                [h, p, ~, stats] = ttest(participant_rhos(valid_participants));

                mean_rho = mean(participant_rhos(valid_participants));

                new_row = {rdm_layers(layer_idx), layer_idx, condition_name, current_time, sum(valid_participants), ...
                    stats.tstat, p, h, mean_rho, NaN, NaN, NaN, false};
                ttest_results = [ttest_results; new_row];
            end
        end
    end

    timepoint_time = toc(timepoint_start);
    timepoint_times = [timepoint_times; timepoint_time];
    fprintf('[Timepoint Complete] %d ms: processed 4 conditions in %.1f sec (%.1f min total)\n\n', ...
        current_time, timepoint_time, toc(overall_start)/60);
end

overall_time = toc(overall_start);
fprintf('========================================\n');
fprintf('ANALYSIS COMPLETE!\n');
fprintf('Total runtime: %.1f minutes (%.1f hours)\n', overall_time/60, overall_time/3600);
fprintf('Average time per timepoint: %.1f seconds\n', overall_time/num_timepoints);
fprintf('========================================\n\n');

% Save RSA cache
fprintf('Saving RSA cache for future use...\n');
save(rsa_cache_file, 'timecourse_RSA', '-v7.3');
fprintf('RSA cache saved to: %s\n', rsa_cache_file);
fprintf('Next time, you can load this cache to skip RSA computation!\n\n');

else
    fprintf('RSA computation skipped - using cached data.\n\n');
end

%% Calculate Statistics from RSA Data
fprintf('========================================\n');
fprintf('CALCULATING STATISTICS FROM RSA DATA\n');
fprintf('========================================\n');

if skip_rsa_computation
    fprintf('Computing t-tests from cached RSA values...\n');

    for t_idx = 1:num_timepoints
        current_time = selected_times(t_idx);

        for cond_idx = 1:num_conditions
            condition_name = conditions{cond_idx};

            for layer_idx = 1:num_layers
                participant_rhos = timecourse_RSA(:, layer_idx, cond_idx, t_idx);
                valid_participants = ~isnan(participant_rhos);

                if sum(valid_participants) >= 3
                    [h, p, ~, stats] = ttest(participant_rhos(valid_participants));
                    mean_rho = mean(participant_rhos(valid_participants));

                    new_row = {rdm_layers(layer_idx), layer_idx, condition_name, current_time, sum(valid_participants), ...
                        stats.tstat, p, h, mean_rho, NaN, NaN, NaN, false};
                    ttest_results = [ttest_results; new_row];
                end
            end
        end

        if mod(t_idx, 25) == 0
            fprintf('  Processed %d/%d timepoints (%.1f%%)\n', t_idx, num_timepoints, 100*t_idx/num_timepoints);
        end
    end

    fprintf('Statistics calculated from cached data!\n');
end

fprintf('========================================\n\n');

%% Multiple Comparison Correction
fprintf('Applying multiple comparison correction...\n');

total_tests = height(ttest_results);
fprintf('Total number of statistical tests: %d\n', total_tests);

all_pvals = ttest_results.pValue;

% Apply Bonferroni correction
bonferroni_alpha = 0.05 / total_tests;
bonferroni_significant = all_pvals < bonferroni_alpha;

% Apply FDR correction (Benjamini-Yekutieli)
fprintf('Applying Benjamini-Yekutieli FDR correction for dependent tests...\n');
[~, ~, ~, fdr_adjusted_pvals] = fdr_by(all_pvals, 0.05, 'dep');
fdr_significant = fdr_adjusted_pvals < 0.05;

ttest_results.Significant = bonferroni_significant;
ttest_results.pValue_FDR = fdr_adjusted_pvals;
ttest_results.Significant_FDR = fdr_significant;

fprintf('Bonferroni correction (α = %.2e): %d/%d (%.2f%%) significant tests\n', ...
    bonferroni_alpha, sum(bonferroni_significant), total_tests, 100*sum(bonferroni_significant)/total_tests);
fprintf('FDR-BY correction (α = 0.05): %d/%d (%.2f%%) significant tests\n', ...
    sum(fdr_significant), total_tests, 100*sum(fdr_significant)/total_tests);

%% Save Results
fprintf('Saving results and creating visualizations...\n');

save(fullfile(result_dir, 'timecourse_RSA_results.mat'), ...
    'timecourse_RSA', 'timecourse_pvals', 'selected_times', 'conditions', ...
    'rdm_layers', 'time_window');

writetable(ttest_results, fullfile(result_dir, 'RSA_timecourse_ttest_results.csv'));

% Create the combined four-condition FDR figure. The significance contours
% are built from the BY-adjusted decisions stored in ttest_results.
create_fdr_visualization(timecourse_RSA, selected_times, conditions, ...
    rdm_layers, result_dir, ttest_results);

fprintf('Time-course RSA analysis completed!\n');
fprintf('Results saved to: %s\n', result_dir);

%% Helper Functions

function [RDM_timepoint, bin_mapping] = calculate_ERP_RDM_from_cache(cached_erp, timepoint_ms, normalizers, participant_id)
    eeg_data = cached_erp.eeg_data;
    non_empty_bins = cached_erp.non_empty_bins;

    % Use the time axis stored in the ERPset (250 Hz: -100:4:596 ms).
    ERP_times = double(cached_erp.erp_times(:)');
    if numel(ERP_times) ~= size(eeg_data, 2)
        error('ERP time-axis length (%d) does not match data (%d samples).', ...
            numel(ERP_times), size(eeg_data, 2));
    end

    [~, timepoint_idx] = min(abs(ERP_times - timepoint_ms));

    if abs(ERP_times(timepoint_idx) - timepoint_ms) > 2
        error('Timepoint %d ms not found in ERP data', timepoint_ms);
    end

    timepoint_data = squeeze(eeg_data(:, timepoint_idx, :));

    if exist('normalizers', 'var') && ~isempty(normalizers)
        timepoint_data = zscore(timepoint_data, 0, 2);
    end

    RDM_timepoint = 1 - corr(timepoint_data, 'Type', 'Spearman'); % EEG RDM.
    RDM_timepoint(eye(size(RDM_timepoint)) == 1) = 0;
    bin_mapping = non_empty_bins;
end

function condition_indices = get_condition_indices(condition, bin_mapping)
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

function RDM_subset = get_cnn_rdm_subset(RDM_images, condition, bin_mapping, condition_indices)
    switch condition
        case 'good_attended'
            mapped_indices = bin_mapping(condition_indices);
            RDM_subset = RDM_images(mapped_indices, mapped_indices);
        case 'bad_attended'
            mapped_indices = bin_mapping(condition_indices) - 360;
            RDM_subset = RDM_images(mapped_indices, mapped_indices);
        case 'good_distracted'
            mapped_indices = bin_mapping(condition_indices) - 360;
            RDM_subset = RDM_images(mapped_indices, mapped_indices);
        case 'bad_distracted'
            mapped_indices = bin_mapping(condition_indices) - 720;
            RDM_subset = RDM_images(mapped_indices, mapped_indices);
        otherwise
            error('Unknown condition: %s', condition);
    end
end

function create_fdr_visualization(timecourse_RSA, selected_times, ...
        conditions, rdm_layers, result_dir, ttest_results)
    % Create one publication-quality 2x2 figure for all four conditions.
    fprintf('Creating combined ResNet50-ImageNet FDR figure...\n');

    num_conditions = numel(conditions);
    num_layers = numel(rdm_layers);
    all_mean_rsa = cell(num_conditions, 1);
    global_min = inf;
    global_max = -inf;

    % Calculate condition means and one shared color scale. Zeros represent
    % missing/uncomputed participant values in the existing RSA arrays.
    for cond_idx = 1:num_conditions
        condition_data = squeeze(timecourse_RSA(:, :, cond_idx, :));
        condition_data(condition_data == 0) = NaN;
        mean_rsa = squeeze(mean(condition_data, 1, 'omitnan'));
        all_mean_rsa{cond_idx} = mean_rsa;

        valid_values = mean_rsa(isfinite(mean_rsa));
        if ~isempty(valid_values)
            global_min = min(global_min, min(valid_values));
            global_max = max(global_max, max(valid_values));
        end
    end

    if ~isfinite(global_min) || ~isfinite(global_max)
        error('Cannot plot the FDR figure because no finite RSA values were found.');
    end
    if global_min == global_max
        global_min = global_min - eps(global_min);
        global_max = global_max + eps(global_max);
    end

    fig = figure('Color', 'white', 'Position', [50, 50, 2000, 1050]);
    layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', ...
        'Padding', 'compact');
    condition_titles = {'Good-Attended Condition', 'Bad-Attended Condition', ...
        'Good-Distracted Condition', 'Bad-Distracted Condition'};

    % Always label the first and final CNN layers; intermediate ticks keep
    % the 49-layer depth readable when the figure is reduced for the paper.
    layer_ticks = unique([1, 10:10:num_layers, num_layers]);

    for cond_idx = 1:num_conditions
        ax = nexttile(layout, cond_idx);
        imagesc(ax, selected_times, 1:num_layers, all_mean_rsa{cond_idx});
        set(ax, 'YDir', 'reverse', 'FontSize', 16, 'LineWidth', 2, ...
            'Box', 'on', 'YTick', layer_ticks);
        clim(ax, [global_min, global_max]);
        colormap(ax, jet);

        xlabel(ax, 'Time (ms)', 'FontSize', 20, 'FontWeight', 'bold');
        ylabel(ax, 'CNN Layer', 'FontSize', 20, 'FontWeight', 'bold');
        title(ax, condition_titles{cond_idx}, 'FontSize', 20, ...
            'FontWeight', 'bold');

        cb = colorbar(ax);
        cb.FontSize = 16;
        cb.Label.String = 'RSA (\rho)';
        cb.Label.FontSize = 18;

        sig_mask = create_fdr_significance_mask(ttest_results, ...
            conditions{cond_idx}, num_layers, selected_times);
        if any(sig_mask(:))
            hold(ax, 'on');
            contour(ax, selected_times, 1:num_layers, double(sig_mask), ...
                [0.5 0.5], 'k-', 'LineWidth', 2);
            hold(ax, 'off');
        end
    end

    output_file = fullfile(result_dir, ...
        'ResNet50_ImageNet_timecourse_RSA_all_conditions.png');
    exportgraphics(fig, output_file, 'Resolution', 300);
    close(fig);
    fprintf('Combined FDR figure saved to: %s\n', output_file);
end

function sig_mask = create_fdr_significance_mask(ttest_results, ...
        condition_name, num_layers, selected_times)
    % Convert the long-form statistics table into layer-by-time mask.
    sig_mask = false(num_layers, numel(selected_times));
    condition_rows = strcmp(ttest_results.Condition, condition_name);
    condition_data = ttest_results(condition_rows, :);

    for row_idx = 1:height(condition_data)
        layer_idx = condition_data.LayerNumber(row_idx);
        time_idx = find(selected_times == ...
            condition_data.Timepoint_ms(row_idx), 1);
        if layer_idx >= 1 && layer_idx <= num_layers && ~isempty(time_idx)
            sig_mask(layer_idx, time_idx) = ...
                logical(condition_data.Significant_FDR(row_idx));
        end
    end
end

function [h, crit_p, adj_ci_cvrg, adj_p] = fdr_by(pvals, q, method)
    % BH ('pdep') or BY ('dep') FDR correction using standard adjusted p-values.
    if nargin < 2 || isempty(q), q = 0.05; end
    if nargin < 3 || isempty(method), method = 'dep'; end
    if ~strcmpi(method, 'dep')
        error('Project standard is Benjamini-Yekutieli; method must be ''dep''.');
    end

    pvals = pvals(:);
    if isempty(pvals) || any(~isfinite(pvals)) || any(pvals < 0 | pvals > 1)
        error('pvals must be a non-empty vector of finite values in [0, 1].');
    end

    s = numel(pvals);
    if strcmpi(method, 'dep')
        c_m = sum(1 ./ (1:s));       % BY: arbitrary dependence
    elseif strcmpi(method, 'pdep')
        c_m = 1;                     % BH: independence/positive dependence
    else
        error('Method must be ''pdep'' (BH) or ''dep'' (BY).');
    end

    [sorted_pvals, sort_ids] = sort(pvals);
    ranks = (1:s)';
    crit_vals = ranks / s * q / c_m;
    max_id = find(sorted_pvals <= crit_vals, 1, 'last');
    if isempty(max_id)
        crit_p = 0;
    else
        crit_p = sorted_pvals(max_id);
    end
    h = pvals <= crit_p;

    raw_adj = sorted_pvals .* s .* c_m ./ ranks;
    adj_p_sorted = min(1, cummin(raw_adj, 'reverse'));
    adj_p = zeros(s, 1);
    adj_p(sort_ids) = adj_p_sorted;
    adj_ci_cvrg = 1 - q;
end
