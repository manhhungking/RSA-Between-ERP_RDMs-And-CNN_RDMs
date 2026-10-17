%% Quick script to regenerate combined figure from saved cluster results
% Use this after cluster permutation analysis is complete

clear; clc; close all;

% Load saved results
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
result_dir = fullfile(repo_dir, 'RSA_Outputs', 'ResNet50-Places365', ...
    'ResNet50-Timecourse-ClusterPermutation-TimeOnly');
saved = load(fullfile(result_dir, 'cluster_permutation_results.mat'));
if isfield(saved, 'rdm_layers')
    layer_names = saved.rdm_layers;
elseif isfield(saved, 'rsm_layers')
    % Backward compatibility with results produced before the RDM migration.
    layer_names = saved.rsm_layers;
else
    error('No CNN layer-name variable found in the saved cluster results.');
end

% Call the visualization function
fprintf('Regenerating combined 4-condition figure...\n');
create_combined_visualization(saved.cluster_results, saved.selected_times, layer_names, result_dir);
fprintf('Done! Check: %s\n', result_dir);

%% Copy of the visualization function (from main script)
function create_combined_visualization(cluster_results, times, layers, save_dir)
    % Create a single large figure with all 4 conditions (2x2 grid)

    conditions = {'good_attended', 'good_distracted', 'bad_attended', 'bad_distracted'};
    titles = {'Good-Attended Condition', 'Good-Distracted Condition', ...
        'Bad-Attended Condition', 'Bad-Distracted Condition'};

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
        ylabel(cb, 't-statistic', 'FontSize', 12);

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

        set(gca, 'FontSize', 12);  % YDir default is 'reverse' (matching individual figures)
    end

    % Add super title
    sgtitle('Cluster-Based Permutation Test Results (All Conditions)', ...
        'FontSize', 20, 'FontWeight', 'bold');

    % Save combined figure
    saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_all_conditions.png'));
    saveas(fig, fullfile(save_dir, 'cluster_permutation_combined_all_conditions.fig'));
    close(fig);

    fprintf('✓ Combined 4-condition figure saved\n');
end
