%% Time-Course RSA Analysis for ResNet50-Places365
% This script performs time-course RSA between CNN layers and ERP data
% Time window: ALL time points from -100ms to 596ms with 4ms resolution
% Statistical analysis: FDR correction (Benjamini-Yekutieli)
% NOTE: For true cluster-based permutation testing, use the dedicated scripts:
%   - Timecourse_RSA_ResNet50_ClusterPermutation_TimeOnly.m
%   - Timecourse_RSA_ResNet50_ClusterPermutation_TimeLayer.m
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
rsm_dir = 'D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA\RSM_files\ResNet50-Places365';

% ResNet50 layer files (49 layers)
rsm_files = [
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

rsm_layers = [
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
result_dir = '../RSA_Results/ResNet50-Places365/ResNet50-Timecourse-AllTimePoints';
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

% Experimental conditions
conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
num_conditions = length(conditions);
num_layers = length(rsm_files);
num_participants = 34; % participants 6-39

%% Preload all CNN RSMs into memory (to avoid repeated disk I/O)
fprintf('Preloading %d CNN RSM files into memory...\n', num_layers);
rsm_data = cell(num_layers,1);
for li = 1:num_layers
    rsm_file_path = fullfile(rsm_dir, rsm_files{li});
    mat_data = load(rsm_file_path);
    mat_vars = fieldnames(mat_data);
    if isempty(mat_vars)
        error('No variable found in %s', rsm_files{li});
    end
    rsm_data{li} = mat_data.(mat_vars{1});
end
fprintf('Preloading complete.\n');

%% Initialize Storage Arrays
% Dimensions: [participants × layers × conditions × timepoints]
timecourse_RSA = zeros(num_participants, num_layers, num_conditions, num_timepoints);
timecourse_pvals = ones(num_participants, num_layers, num_conditions, num_timepoints);

% Check if RSA cache already exists
rsa_cache_file = 'RSA_timecourse_data_cache_resnet50_places365.mat';
skip_rsa_computation = false;

if exist(rsa_cache_file, 'file')
    fprintf('\n========================================\n');
    fprintf('RSA CACHE FOUND!\n');
    fprintf('Cache file: %s\n', rsa_cache_file);
    fprintf('========================================\n');
    
    user_choice = input('RSA cache exists. Load from cache? (y/n): ', 's');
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

%% Load and Prepare Normalization Data
% For time-course RSA, we'll use per-participant normalization
% calculated from the full ERP dataset

if ~skip_rsa_computation
normalizers = struct();
erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';

fprintf('Calculating normalization parameters for all participants...\n');
for participant = 6:39
    try
        participant_file = sprintf('S%d.erp', participant);
        
        % Check if file exists
        full_path = fullfile(erp_folder, participant_file);
        if ~exist(full_path, 'file')
            fprintf('Warning: ERP file not found for participant %d: %s\n', participant, full_path);
            continue;
        end
        
        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
        
        % Identify non-empty bins
        non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
        
        % Define the range of channels to use (4 to 29 = 26 channels)
        selected_channels = 4:29;
        
        % Get all ERP data for this participant: [26 channels x 175 timepoints x bins]
        all_erp_data = ERP.bindata(selected_channels, :, non_empty_bins);
        
        % Calculate overall normalization parameters
        all_data_reshaped = all_erp_data(:);
        normalizers.(['participant_' num2str(participant)]).mean_val = mean(all_data_reshaped);
        normalizers.(['participant_' num2str(participant)]).std_val = std(all_data_reshaped);
        
    catch ME
        fprintf('Warning: Could not load data for participant %d: %s\n', participant, ME.message);
    end
end

fprintf('Normalization parameters calculated for all participants.\n');
end  % End of if ~skip_rsa_computation

%% Preload ALL ERP Data into Memory
if ~skip_rsa_computation
fprintf('\n========================================\n');
fprintf('PRELOADING ALL ERP DATA INTO MEMORY...\n');
fprintf('Loading 34 participants × 175 timepoints × all bins\n');
fprintf('========================================\n');

% Structure to hold all preloaded ERP data
% erp_data_cache{participant_idx} contains the full ERP structure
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
        
        % Load the full ERP file once
        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
        
        % Identify non-empty bins
        non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
        
        % Define the range of channels to use (4 to 29 = 26 channels)
        selected_channels = 4:29;
        
        % Get ERP data: [channels x timepoints x bins]
        eeg_data = ERP.bindata(selected_channels, :, non_empty_bins);
        
        % Store in cache
        erp_data_cache{p_idx}.eeg_data = eeg_data;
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
end  % End of if ~skip_rsa_computation

%% Main Time-Course RSA Loop
if ~skip_rsa_computation
fprintf('Starting time-course RSA analysis...\n');
fprintf('Total work: %d timepoints × %d conditions × %d layers = %d computations\n', ...
    num_timepoints, num_conditions, num_layers, num_timepoints * num_conditions * num_layers);
fprintf('========================================\n');

% Start overall timer
overall_start = tic;

% For estimating time remaining
timepoint_times = [];

% RESTRUCTURED LOOP ORDER: Process all conditions per timepoint
% This way we load each ERP file ONCE per timepoint and use it for all 4 conditions
for t_idx = 1:num_timepoints
    current_time = selected_times(t_idx);
    timepoint_start = tic;
    
    % Calculate progress
    progress_pct = (t_idx / num_timepoints) * 100;
    
    % Estimate time remaining based on average timepoint time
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
    
    % Extract ERP vectors for each participant and ALL conditions for this timepoint
    % Using PRELOADED data - no disk I/O needed!
    % Structure: erp_vecs{p_idx, cond_idx} contains vectorized lower-triangle for that participant and condition
    fprintf('  - Extracting ERP RSMs from preloaded data for 34 participants...\n');
    erp_vecs = cell(num_participants, num_conditions);
    bin_mappings = cell(num_participants,1); % store bin mapping per participant
    for participant_idx = 6:39
        p_idx = participant_idx - 5;
        try
            % Use preloaded data instead of loading from disk
            if isempty(erp_data_cache{p_idx})
                fprintf('  Warning: No cached data for participant %d\n', participant_idx);
                for cond_local = 1:num_conditions
                    erp_vecs{p_idx, cond_local} = [];
                end
                continue;
            end
            
            % Extract RSM for this timepoint from cached data
            [RSM_timepoint, bin_mapping] = calculate_ERP_RSM_from_cache(erp_data_cache{p_idx}, current_time, normalizers, participant_idx);
            bin_mappings{p_idx} = bin_mapping;
            
            % Extract vectors for ALL 4 conditions from this timepoint's RSM
            for cond_local = 1:num_conditions
                cond_name = conditions{cond_local};
                cond_indices = get_condition_indices(cond_name, bin_mapping);
                if isempty(cond_indices)
                    erp_vecs{p_idx, cond_local} = [];
                else
                    RSM_condition = RSM_timepoint(cond_indices, cond_indices);
                    erp_vecs{p_idx, cond_local} = RSM_condition(tril(true(size(RSM_condition)), -1));
                end
            end
        catch ME
            fprintf('  Warning: Error extracting ERP for participant %d at %d ms: %s\n', participant_idx, current_time, ME.message);
            for cond_local = 1:num_conditions
                erp_vecs{p_idx, cond_local} = [];
            end
        end
    end
    
    % Now process all 4 conditions using the preloaded ERP data
    for cond_idx = 1:num_conditions
        condition = conditions{cond_idx};
        fprintf('  - [Condition %d/%d: %s] Processing 49 layers...\n', cond_idx, num_conditions, condition);
        layer_start = tic;

        % Loop through each CNN layer (parallelized)
        layer_rhos_cell = cell(num_layers, 1);
        layer_stats_cell = cell(num_layers, 1);
        layer_rows_cell = cell(num_layers, 1);

        if parallel_enabled
            parfor layer_idx = 1:num_layers
                % NO NEED for EEGLAB in workers - all data is preloaded!
                % Workers only do numeric computation on preloaded data
                
                % Use preloaded CNN RSM for current layer
                RSM_images = rsm_data{layer_idx};

                % Initialize storage for current layer-condition-timepoint
                participant_rhos_local = NaN(num_participants, 1);

                % Process each participant for current timepoint using precomputed ERP vectors
                for participant_idx = 6:39
                    p_idx = participant_idx - 5; % Convert to 1-based indexing
                    try
                        vec_RSM_erp = erp_vecs{p_idx, cond_idx};
                        if isempty(vec_RSM_erp)
                            participant_rhos_local(p_idx) = NaN;
                            continue;
                        end
                        % Get CNN subset for this condition using bin mapping from main thread
                        bin_mapping = bin_mappings{p_idx};
                        if isempty(bin_mapping)
                            participant_rhos_local(p_idx) = NaN;
                            continue;
                        end
                        % Use the helper to extract the correct subset from preloaded RSM
                        RSM_images_condition = get_cnn_rsm_subset(RSM_images, condition, bin_mapping, get_condition_indices(condition, bin_mapping));
                        vec_RSM_cnn = RSM_images_condition(tril(true(size(RSM_images_condition)), -1));

                        if ~isempty(vec_RSM_erp) && ~isempty(vec_RSM_cnn) && length(vec_RSM_erp) == length(vec_RSM_cnn)
                            if gpu_available
                                % GPU-accelerated Spearman correlation
                                % Rank transform on CPU (tiedrank is CPU-only)
                                rank_erp = tiedrank(vec_RSM_erp);
                                rank_cnn = tiedrank(vec_RSM_cnn);
                                % Transfer to GPU and compute Pearson on ranks
                                rank_erp_gpu = gpuArray(rank_erp);
                                rank_cnn_gpu = gpuArray(rank_cnn);
                                participant_rhos_local(p_idx) = gather(corr(rank_erp_gpu, rank_cnn_gpu, 'Type', 'Pearson'));
                            else
                                % CPU-only Spearman
                                participant_rhos_local(p_idx) = corr(vec_RSM_erp, vec_RSM_cnn, 'Type', 'Spearman', 'rows', 'complete');
                            end
                        else
                            participant_rhos_local(p_idx) = NaN;
                        end
                    catch
                        participant_rhos_local(p_idx) = NaN;
                    end
                end

                % Collect results for this layer
                valid_rhos_local = participant_rhos_local(~isnan(participant_rhos_local));
                if length(valid_rhos_local) >= 10
                    [~, p_val_local, ~, stats_local] = ttest(valid_rhos_local, 0, 'Tail', 'right');
                    mean_rho_local = mean(valid_rhos_local);
                    participant_count_local = length(valid_rhos_local);
                    layer_rhos_cell{layer_idx} = valid_rhos_local;
                    layer_stats_cell{layer_idx} = struct('pval', p_val_local, 'tstat', stats_local.tstat, 'meanrho', mean_rho_local, 'n', participant_count_local);
                    layer_rows_cell{layer_idx} = {rsm_layers{layer_idx}, layer_idx, condition, current_time, participant_count_local, stats_local.tstat, p_val_local, false, mean_rho_local, time_window(1), time_window(2), NaN, false};
                else
                    layer_rhos_cell{layer_idx} = [];
                    layer_stats_cell{layer_idx} = [];
                    layer_rows_cell{layer_idx} = [];
                end
            end
        else
            for layer_idx = 1:num_layers
                if mod(layer_idx, 10) == 0
                    fprintf('    Layer: %d/%d\n', layer_idx, num_layers);
                end
                % (existing sequential behavior using preloaded data)
                RSM_images = rsm_data{layer_idx};

                participant_rhos_local = NaN(num_participants, 1);
                for participant_idx = 6:39
                    p_idx = participant_idx - 5;
                    try
                        vec_RSM_erp = erp_vecs{p_idx, cond_idx};
                        if isempty(vec_RSM_erp)
                            participant_rhos_local(p_idx) = NaN;
                            continue;
                        end
                        bin_mapping = bin_mappings{p_idx};
                        if isempty(bin_mapping)
                            participant_rhos_local(p_idx) = NaN;
                            continue;
                        end
                        RSM_images_condition = get_cnn_rsm_subset(RSM_images, condition, bin_mapping, get_condition_indices(condition, bin_mapping));
                        vec_RSM_cnn = RSM_images_condition(tril(true(size(RSM_images_condition)), -1));
                        if ~isempty(vec_RSM_erp) && ~isempty(vec_RSM_cnn) && length(vec_RSM_erp) == length(vec_RSM_cnn)
                            if gpu_available
                                % GPU-accelerated Spearman correlation
                                rank_erp = tiedrank(vec_RSM_erp);
                                rank_cnn = tiedrank(vec_RSM_cnn);
                                rank_erp_gpu = gpuArray(rank_erp);
                                rank_cnn_gpu = gpuArray(rank_cnn);
                                participant_rhos_local(p_idx) = gather(corr(rank_erp_gpu, rank_cnn_gpu, 'Type', 'Pearson'));
                            else
                                % CPU-only Spearman
                                participant_rhos_local(p_idx) = corr(vec_RSM_erp, vec_RSM_cnn, 'Type', 'Spearman', 'rows', 'complete');
                            end
                        else
                            participant_rhos_local(p_idx) = NaN;
                        end
                    catch
                        participant_rhos_local(p_idx) = NaN;
                    end
                end
                valid_rhos_local = participant_rhos_local(~isnan(participant_rhos_local));
                if length(valid_rhos_local) >= 10
                    [~, p_val_local, ~, stats_local] = ttest(valid_rhos_local, 0, 'Tail', 'right');
                    mean_rho_local = mean(valid_rhos_local);
                    participant_count_local = length(valid_rhos_local);
                    layer_rhos_cell{layer_idx} = valid_rhos_local;
                    layer_stats_cell{layer_idx} = struct('pval', p_val_local, 'tstat', stats_local.tstat, 'meanrho', mean_rho_local, 'n', participant_count_local);
                    layer_rows_cell{layer_idx} = {rsm_layers{layer_idx}, layer_idx, condition, current_time, participant_count_local, stats_local.tstat, p_val_local, false, mean_rho_local, time_window(1), time_window(2), NaN, false};
                else
                    layer_rhos_cell{layer_idx} = [];
                    layer_stats_cell{layer_idx} = [];
                    layer_rows_cell{layer_idx} = [];
                end
            end
        end
        
        layer_time = toc(layer_start);
        fprintf('    - Completed condition "%s": 49 layers in %.1f sec (%.2f sec/layer)\n', condition, layer_time, layer_time/num_layers);

        % Consolidate results from layer cells into main structures
        for layer_idx = 1:num_layers
            if ~isempty(layer_rhos_cell{layer_idx})
                valid_rhos = layer_rhos_cell{layer_idx};
                timecourse_RSA(1:length(valid_rhos), layer_idx, cond_idx, t_idx) = valid_rhos;
                stats_local = layer_stats_cell{layer_idx};
                timecourse_pvals(1, layer_idx, cond_idx, t_idx) = stats_local.pval;
                % Append row to ttest_results
                ttest_results = [ttest_results; layer_rows_cell{layer_idx}];
            end
        end
    end  % end condition loop
    
    timepoint_time = toc(timepoint_start);
    timepoint_times = [timepoint_times; timepoint_time]; % Record for ETA calculation
    fprintf('[Timepoint Complete] %d ms: processed 4 conditions in %.1f sec (%.1f min total)\n\n', ...
        current_time, timepoint_time, timepoint_time/60);
        
end  % end timepoint loop

overall_time = toc(overall_start);
fprintf('========================================\n');
fprintf('ANALYSIS COMPLETE!\n');
fprintf('Total runtime: %.1f minutes (%.1f hours)\n', overall_time/60, overall_time/3600);
fprintf('Average time per timepoint: %.1f seconds\n', overall_time/num_timepoints);
fprintf('Average time per condition: %.1f seconds\n', overall_time/(num_conditions*num_timepoints));
fprintf('Total ERP file loads: %d (34 participants × %d timepoints)\n', num_participants * num_timepoints, num_timepoints);
fprintf('========================================\n\n');

% Save RSA cache for future use
fprintf('Saving RSA cache for future use...\n');
save(rsa_cache_file, 'timecourse_RSA', '-v7.3');
fprintf('RSA cache saved to: %s\n', rsa_cache_file);
fprintf('Next time, you can load this cache to skip RSA computation!\n\n');

else
    fprintf('RSA computation skipped - using cached data.\n\n');
end  % End of if ~skip_rsa_computation

%% Calculate Statistics from RSA Data (whether cached or freshly computed)
fprintf('========================================\n');
fprintf('CALCULATING STATISTICS FROM RSA DATA\n');
fprintf('========================================\n');

% If we skipped RSA computation, we need to calculate t-tests from cached data
if skip_rsa_computation
    fprintf('Computing t-tests from cached RSA values...\n');
    
    for t_idx = 1:num_timepoints
        current_time = selected_times(t_idx);
        
        if mod(t_idx, 25) == 0
            fprintf('  Processing timepoint %d/%d (%d ms)...\n', t_idx, num_timepoints, current_time);
        end
        
        for cond_idx = 1:num_conditions
            condition = conditions{cond_idx};
            
            for layer_idx = 1:num_layers
                % Extract RSA values for this layer-condition-timepoint
                layer_rsa_values = timecourse_RSA(:, layer_idx, cond_idx, t_idx);
                valid_rhos = layer_rsa_values(layer_rsa_values ~= 0 & ~isnan(layer_rsa_values));
                
                if length(valid_rhos) >= 10
                    [~, p_val, ~, stats] = ttest(valid_rhos, 0, 'Tail', 'right');
                    mean_rho = mean(valid_rhos);
                    participant_count = length(valid_rhos);
                    
                    % Store p-value
                    timecourse_pvals(1, layer_idx, cond_idx, t_idx) = p_val;
                    
                    % Add to results table
                    new_row = {rsm_layers{layer_idx}, layer_idx, condition, current_time, ...
                               participant_count, stats.tstat, p_val, false, mean_rho, ...
                               time_window(1), time_window(2), NaN, false};
                    ttest_results = [ttest_results; new_row];
                end
            end
        end
    end
    
    fprintf('Statistics calculated from cached data!\n');
end

fprintf('========================================\n\n');

%% Multiple Comparison Correction
fprintf('Applying multiple comparison correction...\n');

% Calculate total number of tests performed
total_tests = height(ttest_results);
fprintf('Total number of statistical tests: %d\n', total_tests);

% Extract p-values from results table for correction
all_pvals = ttest_results.pValue;

% Apply Bonferroni correction
bonferroni_alpha = 0.05 / total_tests;
bonferroni_significant = all_pvals < bonferroni_alpha;

% Apply FDR correction (Benjamini-Yekutieli for dependent tests)
fprintf('Applying Benjamini-Yekutieli FDR correction for dependent tests...\n');
[~, ~, ~, fdr_adjusted_pvals] = fdr_by(all_pvals, 0.05, 'dep');
fdr_significant = fdr_adjusted_pvals < 0.05;

% Update results table with corrected significance
ttest_results.Significant = bonferroni_significant;  % Use Bonferroni as primary
ttest_results.pValue_FDR = fdr_adjusted_pvals;
ttest_results.Significant_FDR = fdr_significant;

fprintf('Bonferroni correction (α = %.2e): %d/%d (%.2f%%) significant tests\n', ...
    bonferroni_alpha, sum(bonferroni_significant), total_tests, 100*sum(bonferroni_significant)/total_tests);
fprintf('FDR-BY correction (α = 0.05): %d/%d (%.2f%%) significant tests\n', ...
    sum(fdr_significant), total_tests, 100*sum(fdr_significant)/total_tests);

% Update timecourse_pvals with corrected significance (using FDR)
for row_idx = 1:height(ttest_results)
    layer_num = ttest_results.LayerNumber(row_idx);
    condition_name = ttest_results.Condition{row_idx};
    timepoint = ttest_results.Timepoint_ms(row_idx);
    
    % Find condition index
    cond_idx = find(strcmp(conditions, condition_name));
    % Find timepoint index
    t_idx = find(selected_times == timepoint);
    
    if ~isempty(cond_idx) && ~isempty(t_idx)
        % Store corrected significance (1 if significant, original p-value if not)
        if fdr_significant(row_idx)
            corrected_pval = fdr_adjusted_pvals(row_idx);
        else
            corrected_pval = 1;  % Non-significant after correction
        end
        timecourse_pvals(1, layer_num, cond_idx, t_idx) = corrected_pval;
    end
end

%% Post-hoc Cluster Identification
fprintf('NOTE: This is NOT true cluster-based permutation testing.\n');
fprintf('For true permutation testing, use TimeOnly/TimeLayer/SlidingWindow scripts.\n');

% Find clusters in FDR-corrected significance masks (post-hoc, not permutation-based)
significant_clusters = identify_significant_clusters(timecourse_RSA, timecourse_pvals, ...
    selected_times, conditions, rsm_layers);

%% Save Results and Create Visualizations
fprintf('Saving results and creating visualizations...\n');

% Save main results
save(fullfile(result_dir, 'timecourse_RSA_results.mat'), ...
    'timecourse_RSA', 'timecourse_pvals', 'selected_times', 'conditions', ...
    'rsm_layers', 'significant_clusters', 'time_window');

% Save detailed results table  
writetable(ttest_results, fullfile(result_dir, 'RSA_timecourse_ttest_results.csv'));

% Create time-course visualizations
create_timecourse_visualizations(timecourse_RSA, timecourse_pvals, selected_times, ...
    conditions, rsm_layers, significant_clusters, result_dir, ttest_results);

fprintf('Time-course RSA analysis completed!\n');
fprintf('Results saved to: %s\n', result_dir);

%% Helper Functions

function [RSM_timepoint, bin_mapping] = calculate_ERP_RSM_from_cache(cached_erp, timepoint_ms, normalizers, participant_id)
    % Calculate ERP RSM for a specific timepoint using PRELOADED data
    % No disk I/O - data is already in memory!
    
    % Extract preloaded data
    eeg_data = cached_erp.eeg_data;  % [channels x timepoints x bins]
    non_empty_bins = cached_erp.non_empty_bins;
    
    % Time axis definition (175 timepoints from -100 to 600 ms)
    num_timepoints = 175;
    start_time = -100;
    end_time = 600;
    ERP_times = linspace(start_time, end_time, num_timepoints);
    
    % Find the timepoint index
    [~, timepoint_idx] = min(abs(ERP_times - timepoint_ms));
    
    if abs(ERP_times(timepoint_idx) - timepoint_ms) > 2  % Allow 2ms tolerance
        error('Timepoint %d ms not found in ERP data (closest: %.1f ms)', timepoint_ms, ERP_times(timepoint_idx));
    end
    
    % Extract data for this timepoint across all bins: [26 channels x bins]
    timepoint_data = squeeze(eeg_data(:, timepoint_idx, :)); 
    
    % Apply normalization if available
    if exist('normalizers', 'var') && ~isempty(normalizers)
        % Apply basic z-score normalization per channel
        timepoint_data = zscore(timepoint_data, 0, 2); % normalize across bins for each channel
    end
    
    % Calculate RSM using Spearman correlation
    RSM_timepoint = corr(timepoint_data, 'Type', 'Spearman');
    
    % Set diagonal to 1 (perfect self-similarity)
    RSM_timepoint(eye(size(RSM_timepoint)) == 1) = 1;
    
    % Create bin mapping (these are the actual bin numbers from ERP file)
    bin_mapping = non_empty_bins;
end

function [RSM_timepoint, bin_mapping] = calculate_ERP_RSM_timepoint(participant, timepoint_ms, ~, normalizers)
    % Calculate ERP RSM for a specific timepoint and condition
    
    % Load ERP data using EEGLAB/ERPLAB format
    erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';
    participant_file = sprintf('S%d.erp', participant);
    
    % Check if file exists
    full_path = fullfile(erp_folder, participant_file);
    if ~exist(full_path, 'file')
        error('ERP file not found: %s', full_path);
    end
    
    % Check if pop_loaderp function is available
    if exist('pop_loaderp', 'file') ~= 2
        error('pop_loaderp function not found. Please ensure ERPLAB is properly installed and initialized.');
    end
    
    % Check if file exists
    full_path = fullfile(erp_folder, participant_file);
    if ~exist(full_path, 'file')
        error('ERP file not found: %s', full_path);
    end
    
    try
        ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
    catch ME
        error('Failed to load ERP file %s: %s', participant_file, ME.message);
    end
    
    % Identify non-empty bins
    non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
    
    % Define the range of channels to use (4 to 29 = 26 channels)
    selected_channels = 4:29;
    
    % Get ERP data: [channels x timepoints x bins]
    eeg_data = ERP.bindata(selected_channels, :, non_empty_bins);
    
    % Time axis definition (175 timepoints from -100 to 600 ms)
    num_timepoints = 175;
    start_time = -100;
    end_time = 600;
    ERP_times = linspace(start_time, end_time, num_timepoints);
    
    % Find the timepoint index
    [~, timepoint_idx] = min(abs(ERP_times - timepoint_ms));
    
    if abs(ERP_times(timepoint_idx) - timepoint_ms) > 2  % Allow 2ms tolerance
        error('Timepoint %d ms not found in ERP data (closest: %.1f ms)', timepoint_ms, ERP_times(timepoint_idx));
    end
    
    % Extract data for this timepoint across all bins: [26 channels x bins]
    timepoint_data = squeeze(eeg_data(:, timepoint_idx, :)); 
    
    % Apply normalization if available
    % Note: For time-course analysis, we use the overall normalization
    % calculated from the full time-condition data
    if exist('normalizers', 'var') && ~isempty(normalizers)
        % Apply basic z-score normalization per channel
        timepoint_data = zscore(timepoint_data, 0, 2); % normalize across bins for each channel
    end
    
    % Calculate RSM using Spearman correlation (keep as correlation, not dissimilarity)
    RSM_timepoint = corr(timepoint_data, 'Type', 'Spearman');
    
    % Keep as RSM (correlation matrix) to be consistent with CNN layer RSMs
    % Set diagonal to 1 (perfect self-similarity)
    RSM_timepoint(eye(size(RSM_timepoint)) == 1) = 1;
    
    % Create bin mapping (these are the actual bin numbers from ERP file)
    bin_mapping = non_empty_bins;
end

function condition_indices = get_condition_indices(condition, bin_mapping)
    % Get indices for specific condition from bin mapping
    % bin_mapping contains the actual bin numbers from the ERP file
    
    switch condition
        case 'good_attended'
            % Find bins in range 1-360
            condition_indices = find(bin_mapping >= 1 & bin_mapping <= 360);
        case 'bad_attended' 
            % Find bins in range 721-1080
            condition_indices = find(bin_mapping >= 721 & bin_mapping <= 1080);
        case 'good_distracted'
            % Find bins in range 361-720
            condition_indices = find(bin_mapping >= 361 & bin_mapping <= 720);
        case 'bad_distracted'
            % Find bins in range 1081-1440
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

function significant_clusters = identify_significant_clusters(timecourse_RSA, timecourse_pvals, ...
    selected_times, conditions, rsm_layers)
    % Identify clusters in FDR-corrected significance masks (post-hoc analysis)
    % NOTE: This does NOT perform permutation testing - it just finds
    % spatially connected regions in already-corrected p-values.
    
    fprintf('  Identifying significant clusters in FDR-corrected results...\n');
    
    num_conditions = size(timecourse_RSA, 3);
    
    significant_clusters = struct();
    
    % Perform cluster analysis for each condition
    for cond_idx = 1:num_conditions
        condition = conditions{cond_idx};
        fprintf('    Processing condition: %s\n', condition);
        
        % Get p-values for this condition [layers x timepoints]
        cond_pvals = squeeze(timecourse_pvals(1, :, cond_idx, :));
        
        % Threshold at p < 0.05
        sig_mask = cond_pvals < 0.05;
        
        % Find connected components (clusters) in time-layer space
        clusters = find_clusters_2d(sig_mask);
        
        significant_clusters.(condition) = clusters;
        
        fprintf('    Found %d significant clusters\n', length(clusters));
    end
end

function clusters = find_clusters_2d(binary_mask)
    % Find connected components in 2D binary mask
    
    [rows, cols] = size(binary_mask);
    visited = false(rows, cols);
    clusters = [];
    cluster_id = 0;
    
    for i = 1:rows
        for j = 1:cols
            if binary_mask(i,j) && ~visited(i,j)
                cluster_id = cluster_id + 1;
                cluster_points = [];
                stack = [i, j];
                
                while ~isempty(stack)
                    current = stack(end,:);
                    stack(end,:) = [];
                    
                    r = current(1); c = current(2);
                    
                    if r >= 1 && r <= rows && c >= 1 && c <= cols && ...
                       binary_mask(r,c) && ~visited(r,c)
                        visited(r,c) = true;
                        cluster_points = [cluster_points; r, c];
                        
                        % Add 8-connected neighbors to stack
                        for dr = -1:1
                            for dc = -1:1
                                if dr ~= 0 || dc ~= 0
                                    stack = [stack; r+dr, c+dc];
                                end
                            end
                        end
                    end
                end
                
                if ~isempty(cluster_points)
                    clusters(end+1).points = cluster_points;
                    clusters(end).size = size(cluster_points, 1);
                end
            end
        end
    end
end

function create_timecourse_visualizations(timecourse_RSA, ~, selected_times, ...
    conditions, rsm_layers, ~, result_dir, ttest_results)
    % Create time-course RSA visualizations
    
    fprintf('  Creating time-course visualizations...\n');
    
    num_conditions = length(conditions);
    
    % FIRST PASS: Calculate mean RSA for ALL conditions to find global min/max
    all_mean_rsa = cell(num_conditions, 1);
    global_min = inf;
    global_max = -inf;
    
    for cond_idx = 1:num_conditions
        % Average across participants (excluding zeros)
        condition_data = timecourse_RSA(:, :, cond_idx, :);
        mean_rsa = zeros(size(condition_data, 2), size(condition_data, 4)); % [layers x timepoints]
        
        for layer_idx = 1:size(condition_data, 2)
            for t_idx = 1:size(condition_data, 4)
                % Get all participants' data for this layer-timepoint combination
                layer_time_data = condition_data(:, layer_idx, 1, t_idx);
                valid_data = layer_time_data(layer_time_data ~= 0);
                if ~isempty(valid_data)
                    mean_rsa(layer_idx, t_idx) = mean(valid_data);
                else
                    mean_rsa(layer_idx, t_idx) = NaN;  % No valid data
                end
            end
        end
        
        all_mean_rsa{cond_idx} = mean_rsa;
        
        % Update global min/max (excluding NaN)
        valid_values = mean_rsa(~isnan(mean_rsa));
        if ~isempty(valid_values)
            global_min = min(global_min, min(valid_values));
            global_max = max(global_max, max(valid_values));
        end
    end
    
    fprintf('  Global RSA range across all conditions: [%.6f, %.6f]\n', global_min, global_max);
    
    % SECOND PASS: Create time-course plots for each condition with SAME color scale
    for cond_idx = 1:num_conditions
        condition = conditions{cond_idx};
        mean_rsa = all_mean_rsa{cond_idx};
        
        % Create larger, publication-ready heatmap
        figure('Position', [100, 100, 1600, 900], 'Color', 'white');
        imagesc(selected_times, 1:length(rsm_layers), mean_rsa);
        
        % Improved colorbar
        cb = colorbar;
        cb.FontSize = 14;
        cb.Label.String = 'RSA (Spearman \rho)';
        cb.Label.FontSize = 16;
        
        % SET SAME COLOR LIMITS FOR ALL CONDITIONS
        caxis([global_min, global_max]);
        
        xlabel('Time (ms)', 'FontSize', 18, 'FontWeight', 'bold');
        ylabel('CNN Layer', 'FontSize', 18, 'FontWeight', 'bold');
        title(sprintf('Time-Course RSA: %s', strrep(condition, '_', ' ')), 'FontSize', 20, 'FontWeight', 'bold');
        colormap('jet');
        
        % Improve axis appearance
        set(gca, 'FontSize', 14, 'LineWidth', 1.5, 'Box', 'on');
        
        % Add significance contours using FDR-corrected results
        sig_mask = create_significance_mask(ttest_results, condition, rsm_layers, selected_times, 'FDR');
        if any(sig_mask(:))  % Check if there are any significant results
            hold on;
            contour(selected_times, 1:length(rsm_layers), double(sig_mask), [0.5 0.5], 'k-', 'LineWidth', 2.5);
            legend('RSA Values', 'Significant (FDR corrected)', 'Location', 'best', 'FontSize', 12);
        end
        
        % Save high-resolution figure
        % saveas(gcf, fullfile(result_dir, sprintf('timecourse_RSA_%s.png', condition)));
        % saveas(gcf, fullfile(result_dir, sprintf('timecourse_RSA_%s.svg', condition)));  % Vector format
        close(gcf);
    end
    
    % Create publication-ready combined plot with all conditions
    figure('Position', [50, 50, 2000, 1600], 'Color', 'white');
    
    % Condition titles for display
    condition_titles = {'Good Attended', 'Bad Attended', 'Good Distracted', 'Bad Distracted'};
    
    % Use tighter subplot spacing
    for cond_idx = 1:num_conditions
        % Create subplot with minimal spacing
        subplot(2, 2, cond_idx);
        
        mean_rsa = all_mean_rsa{cond_idx};
        
        imagesc(selected_times, 1:length(rsm_layers), mean_rsa);
        
        % Improved colorbar
        cb = colorbar;
        cb.FontSize = 14;
        cb.Label.String = 'RSA (\rho)';
        cb.Label.FontSize = 15;
        
        % SET SAME COLOR LIMITS FOR ALL SUBPLOTS
        caxis([global_min, global_max]);
        
        xlabel('Time (ms)', 'FontSize', 16, 'FontWeight', 'bold');
        ylabel('CNN Layer', 'FontSize', 16, 'FontWeight', 'bold');  
        title(condition_titles{cond_idx}, 'FontSize', 17, 'FontWeight', 'bold');
        colormap('jet');
        
        % Improve axis appearance
        set(gca, 'FontSize', 13, 'LineWidth', 1.5, 'Box', 'on');
        
        % Add significance contours using FDR-corrected results
        condition_name = conditions{cond_idx};
        sig_mask = create_significance_mask(ttest_results, condition_name, rsm_layers, selected_times, 'FDR');
        if any(sig_mask(:))  % Check if there are any significant results
            hold on;
            contour(selected_times, 1:length(rsm_layers), double(sig_mask), [0.5 0.5], 'k-', 'LineWidth', 2.5);
        end
    end
    
    % Adjust spacing between subplots - more conservative to avoid overlap
    set(gcf, 'Units', 'normalized');
    for cond_idx = 1:num_conditions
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
        
        % Move left column to the left
        if mod(cond_idx, 2) == 1  % Left column (1 and 3)
            pos(1) = pos(1) - 0.01;  % Move left
        end
        
        % Make wider (all subplots)
        pos(3) = pos(3) * 1.10;
        
        set(gca, 'Position', pos);
    end
    
    % Add main title with correct time range and proper spacing
    sgtitle({'FDR-Corrected RSA Results (All Conditions)', ...
             'Benjamini-Yekutieli correction (p < 0.05)'}, 'FontSize', 16, 'FontWeight', 'bold');
    
    % Save in multiple formats for publication
    saveas(gcf, fullfile(result_dir, 'timecourse_RSA_all_conditions.png'));
    % saveas(gcf, fullfile(result_dir, 'timecourse_RSA_all_conditions.svg'));
    % print(gcf, fullfile(result_dir, 'timecourse_RSA_all_conditions.tiff'), '-dtiff', '-r300');  % 300 DPI TIFF
    close(gcf);
end

function result = find_indices_in_range(bin_mapping, first, last)
    % Find indices in bin_mapping that fall within first and last range
    result = find(bin_mapping >= first & bin_mapping <= last);
end

function sig_mask = create_significance_mask(ttest_results, condition_name, rsm_layers, selected_times, correction_type)
    % Create a 2D significance mask for plotting contours
    % Dimensions: [layers x timepoints]
    
    num_layers = length(rsm_layers);
    num_timepoints = length(selected_times);
    sig_mask = false(num_layers, num_timepoints);
    
    % Filter results for current condition
    condition_rows = strcmp(ttest_results.Condition, condition_name);
    condition_data = ttest_results(condition_rows, :);
    
    % Choose significance column based on correction type
    if strcmpi(correction_type, 'FDR')
        sig_column = condition_data.Significant_FDR;
    else
        sig_column = condition_data.Significant;  % Bonferroni or uncorrected
    end
    
    % Fill in significance mask
    for row_idx = 1:height(condition_data)
        layer_num = condition_data.LayerNumber(row_idx);
        timepoint = condition_data.Timepoint_ms(row_idx);
        is_significant = sig_column(row_idx);
        
        % Find indices in arrays
        time_idx = find(selected_times == timepoint, 1);
        
        if ~isempty(time_idx) && layer_num <= num_layers
            sig_mask(layer_num, time_idx) = is_significant;
        end
    end
end

function [h, crit_p, adj_ci_cvrg, adj_p] = fdr_by(pvals, q, method)
    % Benjamini & Hochberg (1995) and Benjamini & Yekutieli (2001) FDR procedures
    % BH: For independent or positively correlated tests
    % BY: For dependent tests (more conservative)
    
    if nargin < 2
        q = 0.05;
    end
    if nargin < 3
        method = 'dep';
    end
    if ~strcmpi(method, 'dep')
        error('Project standard is Benjamini-Yekutieli; method must be ''dep''.');
    end
    
    pvals = pvals(:);
    s = length(pvals);
    
    if s <= 1
        h = pvals <= q;
        crit_p = q;
        adj_ci_cvrg = [];
        adj_p = pvals;
        return;
    end
    
    [pvals_sorted, sort_ids] = sort(pvals);
    
    if strcmpi(method, 'dep')
        % Benjamini & Yekutieli (2001) procedure for dependent tests
        % Uses correction factor c(m) = sum(1/i) for i=1 to m
        c_m = sum(1 ./ (1:s));  % Approximately log(s) + 0.577216 (Euler's constant)
        fprintf('  FDR correction factor for dependent tests: c(m) = %.4f\n', c_m);
        % Find critical value: p(i) <= (i/m) * (q/c(m))
        crit_p = pvals_sorted(find(pvals_sorted <= (1:s)' / s * q / c_m, 1, 'last'));
    else
        % Benjamini & Hochberg (1995) procedure for independent tests
        % Find critical value: p(i) <= (i/m) * q
        crit_p = pvals_sorted(find(pvals_sorted <= (1:s)' / s * q, 1, 'last'));
    end
    
    if isempty(crit_p)
        crit_p = 0;
    end
    
    h = pvals <= crit_p;
    
    % Adjusted p-values
    adj_p = zeros(size(pvals));
    adj_p_sorted = zeros(size(pvals_sorted));
    
    if strcmpi(method, 'dep')
        % BY adjusted p-values: multiply by c(m)
        adj_p_sorted(s) = min(pvals_sorted(s) * c_m, 1);
        for i = (s-1):-1:1
            adj_p_sorted(i) = min(adj_p_sorted(i+1), pvals_sorted(i) * s / i * c_m);
        end
    else
        % BH adjusted p-values
        adj_p_sorted(s) = pvals_sorted(s);
        for i = (s-1):-1:1
            adj_p_sorted(i) = min(adj_p_sorted(i+1), pvals_sorted(i) * s / i);
        end
    end
    
    adj_p(sort_ids) = adj_p_sorted;
    adj_p = min(adj_p, 1);  % Ensure adjusted p-values don't exceed 1
    
    adj_ci_cvrg = 1 - q;
end
