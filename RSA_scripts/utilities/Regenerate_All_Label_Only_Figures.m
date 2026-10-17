function Regenerate_All_Label_Only_Figures(mode)
%% Regenerate combined RSA figures without recomputing any statistics
% Reads saved participant-level RSA, FDR tables, and cluster-permutation
% results. Only PNG/PDF display outputs are replaced.
% Pass mode='fdr' to regenerate only the six canonical FDR figures.

if nargin < 1 || isempty(mode)
    mode = 'all';
end
mode = validatestring(mode, {'all', 'fdr', 'cluster'});

script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
models = {'AlexNet', 'ResNet18', 'ResNet50'};
datasets = {'Places365', 'ImageNet'};
conditions = {'good_attended', 'bad_attended', ...
    'good_distracted', 'bad_distracted'};
titles = {'Good-Attended Condition', 'Bad-Attended Condition', ...
    'Good-Distracted Condition', 'Bad-Distracted Condition'};
fdr_output_files = {};
cluster_output_files = {};

for model_idx = 1:numel(models)
    model_name = models{model_idx};
    for dataset_idx = 1:numel(datasets)
        dataset_name = datasets{dataset_idx};
        if any(strcmp(mode, {'all', 'fdr'}))
            fdr_output_files{end + 1} = regenerate_fdr_figure( ...
                repo_dir, model_name, dataset_name, conditions, titles); %#ok<AGROW>
        end
        if any(strcmp(mode, {'all', 'cluster'}))
            cluster_output_files{end + 1} = regenerate_cluster_figure( ...
                repo_dir, model_name, dataset_name, conditions, titles); %#ok<AGROW>
        end
    end
    if strcmp(mode, 'all')
        regenerate_delta_figure(repo_dir, model_name, conditions, titles);
    end
end

if ~isempty(fdr_output_files)
    trim_common_white_border(fdr_output_files, 6, 'FDR');
end
if ~isempty(cluster_output_files)
    trim_common_white_border(cluster_output_files, 6, 'cluster');
end

if strcmp(mode, 'fdr')
    fprintf(['\nRegenerated six canonical FDR figures from saved results only. ' ...
        'No RSA or FDR statistics were recomputed.\n']);
elseif strcmp(mode, 'cluster')
    fprintf(['\nRegenerated six canonical cluster figures from saved results only. ' ...
        'No RSA or permutation statistics were recomputed.\n']);
else
    fprintf(['\nRegenerated 15 combined figures from saved results only. ' ...
        'No RSA, FDR, or permutation statistics were recomputed.\n']);
end
end

function output_file = regenerate_fdr_figure(repo_dir, model_name, dataset_name, conditions, titles)
result_dir = fullfile(repo_dir, 'RSA_Outputs', ...
    sprintf('%s-%s', model_name, dataset_name), ...
    sprintf('%s-Timecourse-AllTimePoints', model_name));
mat_file = fullfile(result_dir, 'timecourse_RSA_results.mat');
csv_file = fullfile(result_dir, 'RSA_timecourse_ttest_results.csv');
assert(exist(mat_file, 'file') == 2 && exist(csv_file, 'file') == 2, ...
    'Missing saved FDR inputs for %s-%s.', model_name, dataset_name);

S = load(mat_file, 'timecourse_RSA', 'selected_times');
R = readtable(csv_file, 'VariableNamingRule', 'preserve');
n_layers = size(S.timecourse_RSA, 2);
times = S.selected_times(:)';

fig = figure('Visible', 'off', 'Color', 'white', ...
    'Position', [50, 50, 2000, 1050]);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

all_mean = squeeze(mean(S.timecourse_RSA, 1, 'omitnan'));
finite_values = all_mean(isfinite(all_mean));
climits = [min(finite_values), max(finite_values)];

for cond_idx = 1:numel(conditions)
    ax = nexttile(layout);
    mean_map = squeeze(mean(S.timecourse_RSA(:, :, cond_idx, :), 1, 'omitnan'));
    imagesc(ax, times, 1:n_layers, mean_map);
    set(ax, 'YDir', 'reverse', 'FontSize', 16, 'LineWidth', 2, ...
        'YLim', [0.5 n_layers + 0.5], ...
        'YTick', layer_ticks(n_layers));
    colormap(ax, jet);
    clim(ax, climits);
    cb = colorbar(ax);
    cb.FontSize = 16;
    cb.Label.String = 'RSA (\rho)';
    cb.Label.FontSize = 18;
    hold(ax, 'on');
    xline(ax, 0, 'k--', 'LineWidth', 1.5);

    sig_mask = false(n_layers, numel(times));
    cond_rows = strcmp(string(R.Condition), conditions{cond_idx});
    rows = R(cond_rows, :);
    for row = 1:height(rows)
        layer_idx = rows.LayerNumber(row);
        [~, time_idx] = min(abs(times - rows.Timepoint_ms(row)));
        if layer_idx >= 1 && layer_idx <= n_layers && ...
                logical(rows.Significant_FDR(row))
            sig_mask(layer_idx, time_idx) = true;
        end
    end
    if any(sig_mask, 'all')
        contour(ax, times, 1:n_layers, double(sig_mask), [0.5 0.5], ...
            'k-', 'LineWidth', 2.5);
    end
    hold(ax, 'off');
    title(ax, titles{cond_idx}, 'FontSize', 20, 'FontWeight', 'bold');
    xlabel(ax, 'Time (ms)', 'FontSize', 20, 'FontWeight', 'bold');
    ylabel(ax, 'CNN Layer', 'FontSize', 20, 'FontWeight', 'bold');
end

base_token = sprintf('%s_%s_timecourse_RSA_all_conditions', ...
    model_name, dataset_name);
output_file = fullfile(result_dir, [base_token '.png']);
temp_file = [tempname(result_dir) '.png'];
% Use a fixed paper canvas instead of exportgraphics' content-dependent
% bounding box. This guarantees identical raster dimensions for all six
% model-pretraining figures and matches the established 5219 x 2782 layout.
output_dpi = 300;
target_width_px = 5219;
target_height_px = 2782;
set(fig, 'PaperUnits', 'inches', ...
    'PaperPosition', [0, 0, target_width_px / output_dpi, ...
        target_height_px / output_dpi], ...
    'PaperSize', [target_width_px / output_dpi, ...
        target_height_px / output_dpi], ...
    'InvertHardcopy', 'off');
print(fig, temp_file, '-dpng', sprintf('-r%d', output_dpi));
close(fig);
[move_ok, move_message] = movefile(temp_file, output_file, 'f');
assert(move_ok, 'Could not replace %s: %s', output_file, move_message);
fprintf('FDR figure: %s-%s\n', model_name, dataset_name);
end

function trim_common_white_border(files, margin_px, figure_kind)
% Remove only the outer border that is blank in every canonical figure.
% A common crop preserves identical dimensions and aligned axes across all
% model-pretraining images while avoiding wasted space in LaTeX.
top = inf;
left = inf;
bottom = 0;
right = 0;
reference_size = [];

for file_idx = 1:numel(files)
    image_data = imread(files{file_idx});
    if isempty(reference_size)
        reference_size = size(image_data);
    else
        assert(isequal(size(image_data), reference_size), ...
            'Canonical %s figures must have identical dimensions before trimming.', ...
            figure_kind);
    end
    content_mask = any(image_data(:, :, 1:min(3, size(image_data, 3))) < 250, 3);
    content_rows = find(any(content_mask, 2));
    content_cols = find(any(content_mask, 1));
    assert(~isempty(content_rows) && ~isempty(content_cols), ...
        'No visible content found in %s.', files{file_idx});
    top = min(top, content_rows(1));
    bottom = max(bottom, content_rows(end));
    left = min(left, content_cols(1));
    right = max(right, content_cols(end));
end

top = max(1, top - margin_px);
bottom = min(reference_size(1), bottom + margin_px);
left = max(1, left - margin_px);
right = min(reference_size(2), right + margin_px);
pixels_per_meter = round(300 / 0.0254);

for file_idx = 1:numel(files)
    image_data = imread(files{file_idx});
    image_data = image_data(top:bottom, left:right, :);
    imwrite(image_data, files{file_idx}, 'png', ...
        'ResolutionUnit', 'meter', ...
        'XResolution', pixels_per_meter, ...
        'YResolution', pixels_per_meter);
end

fprintf('Trimmed common blank border: all %s figures are %d x %d px.\n', ...
    figure_kind, right - left + 1, bottom - top + 1);
end

function output_file = regenerate_cluster_figure(repo_dir, model_name, dataset_name, conditions, titles)
result_dir = fullfile(repo_dir, 'RSA_Outputs', ...
    sprintf('%s-%s', model_name, dataset_name), ...
    sprintf('%s-Timecourse-ClusterPermutation-TimeOnly', model_name));
mat_file = fullfile(result_dir, 'cluster_permutation_results.mat');
assert(exist(mat_file, 'file') == 2, ...
    'Missing saved cluster input for %s-%s.', model_name, dataset_name);
S = load(mat_file, 'cluster_results', 'selected_times');
times = S.selected_times(:)';

first_result = S.cluster_results.(conditions{1});
n_layers = size(first_result.observed_tvals, 1);
fig = figure('Visible', 'off', 'Color', 'white', ...
    'Position', [50, 50, 2000, 1050]);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

for cond_idx = 1:numel(conditions)
    ax = nexttile(layout);
    results = S.cluster_results.(conditions{cond_idx});
    imagesc(ax, times, 1:n_layers, results.observed_tvals);
    set(ax, 'YDir', 'reverse', 'FontSize', 16, 'LineWidth', 2, ...
        'YLim', [0.5 n_layers + 0.5], ...
        'YTick', layer_ticks(n_layers));
    colormap(ax, jet);
    cb = colorbar(ax);
    cb.FontSize = 16;
    cb.Label.String = {'t-statistic', '(brain-CNN similarity)'};
    cb.Label.FontSize = 18;
    hold(ax, 'on');
    xline(ax, 0, 'k--', 'LineWidth', 1.5);

    clusters = results.observed_clusters;
    sig_mask = logical(results.significant_mask(:)');
    for cluster_idx = find(sig_mask)
        cluster = clusters(cluster_idx);
        if isfield(cluster, 'time_range')
            time_idx = cluster.time_range(1):cluster.time_range(end);
        else
            time_idx = cluster.start_timepoint:cluster.end_timepoint;
        end
        plot(ax, times(time_idx([1 end])), [cluster.layer cluster.layer], ...
            'k-', 'LineWidth', 3);
    end
    hold(ax, 'off');
    title(ax, titles{cond_idx}, 'FontSize', 20, 'FontWeight', 'bold');
    xlabel(ax, 'Time (ms)', 'FontSize', 20, 'FontWeight', 'bold');
    ylabel(ax, 'CNN Layer', 'FontSize', 20, 'FontWeight', 'bold');
end

base_token = lower(sprintf('%s_%s_cluster_permutation_combined_timeonly', ...
    model_name, dataset_name));
output_file = fullfile(result_dir, [base_token '.png']);
temp_file = [tempname(result_dir) '.png'];
% Match the wide manuscript layout used by the preferred cluster figures.
% A fixed canvas also prevents model-dependent output dimensions.
output_dpi = 300;
target_width_px = 5214;
target_height_px = 2777;
set(fig, 'PaperUnits', 'inches', ...
    'PaperPosition', [0, 0, target_width_px / output_dpi, ...
        target_height_px / output_dpi], ...
    'PaperSize', [target_width_px / output_dpi, ...
        target_height_px / output_dpi], ...
    'InvertHardcopy', 'off');
print(fig, temp_file, '-dpng', sprintf('-r%d', output_dpi));
close(fig);
[move_ok, move_message] = movefile(temp_file, output_file, 'f');
assert(move_ok, 'Could not replace %s: %s', output_file, move_message);
fprintf('Cluster figure: %s-%s\n', model_name, dataset_name);
end

function regenerate_delta_figure(repo_dir, model_name, conditions, titles)
result_dir = fullfile(repo_dir, 'RSA_Difference_Significant', model_name);
mat_file = fullfile(result_dir, ...
    sprintf('%s_DeltaRSA_ClusterPermutation_Results.mat', model_name));
assert(exist(mat_file, 'file') == 2, ...
    'Missing saved Delta RSA result for %s.', model_name);
S = load(mat_file, 'cluster_results', 'selected_times', 'num_layers');
times = S.selected_times(:)';

fig = figure('Visible', 'off', 'Color', 'white', ...
    'Position', [50, 50, 2000, 1300]);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for cond_idx = 1:numel(conditions)
    ax = nexttile(layout);
    results = S.cluster_results.(conditions{cond_idx});
    imagesc(ax, times, 1:S.num_layers, results.observed_tvals);
    max_abs = max(abs(results.observed_tvals), [], 'all');
    clim(ax, [-max_abs max_abs]);
    colormap(ax, redblue_map(256));
    set(ax, 'YDir', 'reverse', 'FontSize', 12, 'LineWidth', 1, ...
        'YLim', [0.5 S.num_layers + 0.5], ...
        'YTick', layer_ticks(S.num_layers));
    cb = colorbar(ax);
    cb.Label.String = {'\Delta t-statistic', '(Places365 - ImageNet)'};
    cb.Label.FontSize = 13;
    hold(ax, 'on');
    xline(ax, 0, 'k--', 'LineWidth', 1.2);
    clusters = results.observed_clusters;
    if isfield(results, 'significant_indices')
        sig_indices = results.significant_indices;
    else
        sig_indices = find([clusters.pval] < 0.05);
    end
    for cluster_idx = sig_indices
        cluster = clusters(cluster_idx);
        plot(ax, times([cluster.start_timepoint cluster.end_timepoint]), ...
            [cluster.layer cluster.layer], 'k-', 'LineWidth', 3);
    end
    hold(ax, 'off');
    title(ax, titles{cond_idx}, 'FontSize', 16, 'FontWeight', 'bold');
    xlabel(ax, 'Time (ms)', 'FontSize', 14, 'FontWeight', 'bold');
    ylabel(ax, 'CNN Layer', 'FontSize', 14, 'FontWeight', 'bold');
end
exportgraphics(fig, fullfile(result_dir, ...
    sprintf('%s_DeltaRSA_AllConditions.png', model_name)), ...
    'Resolution', 300, 'BackgroundColor', 'white');
close(fig);
fprintf('Delta figure: %s\n', model_name);
end

function ticks = layer_ticks(n_layers)
ticks = unique([1, round(linspace(1, n_layers, min(6, n_layers))), n_layers]);
end

function cmap = redblue_map(n)
n_blue = floor(n / 2);
n_red = n - n_blue;
cmap = [linspace(0, 1, n_blue)', linspace(0, 1, n_blue)', ones(n_blue, 1); ...
    ones(n_red, 1), linspace(1, 0, n_red)', linspace(1, 0, n_red)'];
end
