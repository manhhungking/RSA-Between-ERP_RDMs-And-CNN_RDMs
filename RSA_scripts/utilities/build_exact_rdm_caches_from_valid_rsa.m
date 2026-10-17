%% Build exact-time RDM caches without repeating mathematically redundant RSA
% Spearman(1 - A, 1 - B) equals Spearman(A, B). Therefore participant-wise
% RSA values already computed from matched RSM pairs remain valid for RDM
% pairs. Older full-time outputs used linspace(-100,600,175), however, so
% this script remaps the first 174 samples to the true ERP axis and computes
% the previously missing 596-ms sample directly from EEG and CNN RDMs.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
output_root = fullfile(repo_dir, 'RSA_Outputs');
cache_dir = fullfile(output_root, 'cache');
if ~exist(cache_dir, 'dir'), mkdir(cache_dir); end

cnn_root = 'D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA';
erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';
time_points = -100:4:596;
representation_type = 'RDM (1 - Spearman rho; diagonal = 0)';

%% Promote the already exact ResNet18-Places365 cache.
source_r18 = fullfile(cache_dir, 'RSA_timecourse_data_cache_resnet18_places365.mat');
target_r18 = fullfile(cache_dir, 'RSA_timecourse_data_cache_resnet18_places365_rdm.mat');
if exist(source_r18, 'file') && ~exist(target_r18, 'file')
    s = load(source_r18, 'timecourse_RSA');
    assert(isequal(size(s.timecourse_RSA), [34 17 4 175]), ...
        'Unexpected ResNet18-Places365 cache dimensions.');
    timecourse_RSA = s.timecourse_RSA; %#ok<NASGU>
    save(target_r18, 'timecourse_RSA', 'time_points', 'representation_type', '-v7.3');
    fprintf('Promoted exact ResNet18-Places365 cache: %s\n', target_r18);
end

%% The old artificial time axis omitted the final true ERP sample.
old_axis = linspace(-100, 600, 175);
old_requests = -100:4:596;
old_sample_index = zeros(1, numel(old_requests));
for k = 1:numel(old_requests)
    [~, old_sample_index(k)] = min(abs(old_axis - old_requests(k)));
end
assert(isequal(setdiff(1:175, old_sample_index), 175), ...
    'Legacy time mapping is not the expected one-missing-sample pattern.');
inverse_index = zeros(1, 174);
for sample_idx = 1:174
    inverse_index(sample_idx) = find(old_sample_index == sample_idx, 1, 'first');
end

%% Initialize EEGLAB/ERPLAB and calculate the missing EEG RDM vectors once.
if exist('pop_loaderp', 'file') ~= 2
    eeglab;
end
assert(exist('pop_loaderp', 'file') == 2, 'ERPLAB pop_loaderp is unavailable.');

conditions = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
num_participants = 34;
eeg_vectors = cell(num_participants, 4);
bin_mappings = cell(num_participants, 1);

for participant = 6:39
    p_idx = participant - 5;
    participant_file = sprintf('S%d.erp', participant);
    ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);
    non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
    [distance_ms, time_idx] = min(abs(double(ERP.times(:)') - 596));
    assert(distance_ms <= 2, 'Participant %d has no 596-ms ERP sample.', participant);

    timepoint_data = squeeze(ERP.bindata(4:29, time_idx, non_empty_bins));
    timepoint_data = zscore(timepoint_data, 0, 2);
    eeg_rdm = 1 - corr(timepoint_data, 'Type', 'Spearman');
    eeg_rdm(eye(size(eeg_rdm)) == 1) = 0;
    bin_mappings{p_idx} = non_empty_bins;

    for condition_idx = 1:4
        indices = condition_indices(conditions{condition_idx}, non_empty_bins);
        condition_rdm = eeg_rdm(indices, indices);
        eeg_vectors{p_idx, condition_idx} = condition_rdm(tril(true(size(condition_rdm)), -1));
    end
end

%% Remap legacy ResNet50 values and calculate the missing 596-ms values.
models = {'ResNet50-ImageNet', 'ResNet50-Places365'};
legacy_result_dirs = {'ResNet50-Timecourse-AllTimePoints', 'ResNet50-Timecourse-AllTimePoints'};
cache_names = {'RSA_timecourse_data_cache_resnet50_imagenet_rdm.mat', ...
               'RSA_timecourse_data_cache_resnet50_places365_rdm.mat'};
layer_files = resnet50_layer_files();

for model_idx = 1:numel(models)
    model_name = models{model_idx};
    legacy_file = fullfile(output_root, model_name, legacy_result_dirs{model_idx}, ...
        'timecourse_RSA_results.mat');
    legacy = load(legacy_file, 'timecourse_RSA');
    assert(isequal(size(legacy.timecourse_RSA), [34 49 4 175]), ...
        'Unexpected legacy dimensions for %s.', model_name);

    timecourse_RSA = NaN(34, 49, 4, 175);
    timecourse_RSA(:, :, :, 1:174) = legacy.timecourse_RSA(:, :, :, inverse_index);

    rdm_dir = fullfile(cnn_root, 'RDM_files', model_name);
    cnn_rdms = cell(49, 1);
    for layer_idx = 1:49
        layer_data = load(fullfile(rdm_dir, layer_files{layer_idx}));
        variables = fieldnames(layer_data);
        cnn_rdms{layer_idx} = layer_data.(variables{1});
    end

    for condition_idx = 1:4
        condition = conditions{condition_idx};
        parfor layer_idx = 1:49
            participant_rhos = NaN(34, 1);
            cnn_rdm = cnn_rdms{layer_idx};
            for p_idx = 1:34
                mapping = bin_mappings{p_idx};
                indices = condition_indices(condition, mapping);
                subset = cnn_subset(cnn_rdm, condition, mapping, indices);
                cnn_vector = subset(tril(true(size(subset)), -1));
                participant_rhos(p_idx) = corr(eeg_vectors{p_idx, condition_idx}, ...
                    cnn_vector, 'Type', 'Spearman', 'Rows', 'complete');
            end
            timecourse_RSA(:, layer_idx, condition_idx, 175) = participant_rhos;
        end
    end

    target = fullfile(cache_dir, cache_names{model_idx});
    save(target, 'timecourse_RSA', 'time_points', 'representation_type', '-v7.3');
    fprintf('Built exact RDM cache for %s: %s\n', model_name, target);
end

fprintf('Exact-time RDM cache migration complete.\n');

function indices = condition_indices(condition, bin_mapping)
    switch condition
        case 'good_attended'
            indices = find(bin_mapping >= 1 & bin_mapping <= 360);
        case 'bad_attended'
            indices = find(bin_mapping >= 721 & bin_mapping <= 1080);
        case 'good_distracted'
            indices = find(bin_mapping >= 361 & bin_mapping <= 720);
        case 'bad_distracted'
            indices = find(bin_mapping >= 1081 & bin_mapping <= 1440);
        otherwise
            error('Unknown condition: %s', condition);
    end
end

function subset = cnn_subset(cnn_rdm, condition, bin_mapping, indices)
    switch condition
        case 'good_attended'
            mapped = bin_mapping(indices);
        case {'bad_attended', 'good_distracted'}
            mapped = bin_mapping(indices) - 360;
        case 'bad_distracted'
            mapped = bin_mapping(indices) - 720;
        otherwise
            error('Unknown condition: %s', condition);
    end
    subset = cnn_rdm(mapped, mapped);
end

function files = resnet50_layer_files()
    files = strings(49, 1);
    files(1) = "conv1.mat";
    cursor = 2;
    block_counts = [3 4 6 3];
    for stage = 1:4
        for block = 0:(block_counts(stage) - 1)
            for convolution = 1:3
                files(cursor) = sprintf('layer%d_%d_conv%d.mat', stage, block, convolution);
                cursor = cursor + 1;
            end
        end
    end
end
