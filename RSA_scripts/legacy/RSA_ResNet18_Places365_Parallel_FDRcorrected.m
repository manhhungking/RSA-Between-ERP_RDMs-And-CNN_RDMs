% Start timing
overall_timer = tic;

% Set up parallel pool using maximum available cores
numCores = feature('numcores');
if isempty(gcp('nocreate'))
    parpool('local', numCores);
end

% Path to layers' RSMs
rsm_dir = 'D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA\RSM_files\ResNet18-Places365';
% List of all RSM file names
rsm_files = [
    "conv1.mat",
    "layer1_0_conv1.mat",
    "layer1_0_conv2.mat",
    "layer1_1_conv1.mat",
    "layer1_1_conv2.mat",
    "layer2_0_conv1.mat",
    "layer2_0_conv2.mat",
    "layer2_1_conv1.mat",
    "layer2_1_conv2.mat",
    "layer3_0_conv1.mat",
    "layer3_0_conv2.mat",
    "layer3_1_conv1.mat",
    "layer3_1_conv2.mat",
    "layer4_0_conv1.mat",
    "layer4_0_conv2.mat",
    "layer4_1_conv1.mat",
    "layer4_1_conv2.mat",
];

rsm_layers = [
    "conv1",
    "layer1_0_conv1",
    "layer1_0_conv2",
    "layer1_1_conv1",
    "layer1_1_conv2",
    "layer2_0_conv1",
    "layer2_0_conv2",
    "layer2_1_conv1",
    "layer2_1_conv2",
    "layer3_0_conv1",
    "layer3_0_conv2",
    "layer3_1_conv1",
    "layer3_1_conv2",
    "layer4_0_conv1",
    "layer4_0_conv2",
    "layer4_1_conv1",
    "layer4_1_conv2",
];

% Initialize result directory
result_dir = './RSA_Results/ResNet18-Parallel-Normalization';
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

% Variable to save RSA results for all 39 participants, 4 for 4 cases
% RSA_all = zeros(length(conditions), 6, length(rsm_files), 39, 4);

% List of clusters
clusters.attended = [184 232; 256 300; 344 528];
clusters.distracted = [60 84; 188 220; 284 312; 364 416; 424 464; 500 536];
conditions = {'attended', 'distracted'};

% Initialize results table
ttest_results = table('Size', [0 12], ...
    'VariableTypes', {'string', 'double', 'double', 'double', 'string', 'string', 'double', 'double', 'double', 'double', 'double', 'string'}, ...
    'VariableNames', {'Layer', 'LayerNumber', 'ClusterStart', 'ClusterEnd',  'Attention', 'GoodBad', 'tValue', 'pValue', 'Significant', 'MeanRhoValue', 'FDR_pValue', 'FDR_Significant'});

for cond = 1:length(conditions)
    cluster_list = clusters.(conditions{cond});  % Get the cluster list
    % Loop through each cluster
    for cluster_idx = 1:size(cluster_list, 1)
        cluster_range = cluster_list(cluster_idx, :);
        num_timepoints = round((cluster_range(2) - cluster_range(1)) / 4);  % Compute timepoint step
        disp(['Processing ', conditions{cond}, ' Cluster ', num2str(cluster_idx), ...
              ' (', num2str(cluster_range(1)), '-', num2str(cluster_range(2)), ' ms, Step: ', num2str(num_timepoints), ' ms)']);

        %% Parallel boxplot (grouped by RSA layers)
        num_layers = length(rsm_files);
        all_rho_values_good = cell(num_layers, 1);
        all_rho_values_bad = cell(num_layers, 1);

        p_values_all = zeros(16, 2); % Store p values of each boxplot for putting asterisk

        % Loop through each RSM file
        for file_idx = 1:num_layers
            disp(['Processing RSM file: ', num2str(file_idx)]);
            % Dynamically load the RSM file
            rsm_file_path = fullfile(rsm_dir, rsm_files{file_idx});
            mat_data = load(rsm_file_path);

            % Get the variable name dynamically (assumes only one variable per file)
            mat_vars = fieldnames(mat_data);

            if isempty(mat_vars)
                error(['No variable found in ', rsm_files{file_idx}]);
            end

            RSM_images = mat_data.(mat_vars{1});  % Access the first variable dynamically

            % Define ERP_times manually based on the provided epoch range and sampling rate
            num_timepoints = 175;
            start_time = -100;  % Start of epoch in ms
            end_time = 600;     % End of epoch in ms
            ERP_times = linspace(start_time, end_time, num_timepoints);
            % disp(['Number of timepoints: ', num2str(num_timepoints)]);

            num_participants = 39;
            % Initialize storage for results
            all_rho_values_good_attended = zeros(num_participants, 1);
            all_rho_values_bad_attended = zeros(num_participants, 1);
            all_rho_values_good_distracted = zeros(num_participants, 1);
            all_rho_values_bad_distracted = zeros(num_participants, 1);

            % save_dir = fullfile(result_dir, conditions{cond}, sprintf('Cluster_%d', cluster_idx));
            % if ~exist(save_dir, 'dir')
            %     mkdir(save_dir);
            % end

            % Loop through each participant
            parfor participant_idx = 6:39

                disp(['Processing participant: S', num2str(participant_idx)]);
                % Compute each participant's ERP RSM matrices (time-course data)
                [RSM_matrices, bin_mapping] = calculate_ERP_RSM(participant_idx, cluster_range);

                % Separate conditions for each category
                good_attended_indices = FindIndinces(bin_mapping, 1, 360);
                good_distracted_indices = FindIndinces(bin_mapping, 361, 720);
                bad_attended_indices = FindIndinces(bin_mapping, 721, 1080);
                bad_distracted_indices = FindIndinces(bin_mapping, 1081, 1440);

                % Subset RSM of ERP for each specific case
                RSM_good_attended = RSM_matrices(good_attended_indices, good_attended_indices);  % Subset for good attended
                RSM_bad_attended = RSM_matrices(bad_attended_indices, bad_attended_indices);  % Subset for bad attended
                RSM_good_distracted = RSM_matrices(good_distracted_indices, good_distracted_indices);  % Subset for good distracted
                RSM_bad_distracted = RSM_matrices(bad_distracted_indices, bad_distracted_indices);  % Subset for bad distracted

                % Extract lower triangles (excluding diagonal) of the ERP RSMs
                vec_RSM_good_attended = RSM_good_attended(tril(true(size(RSM_good_attended)), -1));
                vec_RSM_bad_attended = RSM_bad_attended(tril(true(size(RSM_bad_attended)), -1));
                vec_RSM_good_distracted = RSM_good_distracted(tril(true(size(RSM_good_distracted)), -1));
                vec_RSM_bad_distracted = RSM_bad_distracted(tril(true(size(RSM_bad_distracted)), -1));

                % Subset the RSM_images into good and bad image portions
                RSM_images_good_attended = RSM_images(bin_mapping(good_attended_indices), bin_mapping(good_attended_indices));
                RSM_images_bad_attended = RSM_images(bin_mapping(bad_attended_indices)-360, bin_mapping(bad_attended_indices)-360);
                RSM_images_good_distracted = RSM_images(bin_mapping(good_distracted_indices)-360, bin_mapping(good_distracted_indices)-360);
                RSM_images_bad_distracted = RSM_images(bin_mapping(bad_distracted_indices)-720, bin_mapping(bad_distracted_indices)-720);

                % Extract lower triangles (excluding diagonal) of the image RSMs
                vec_RSM_images_good_attended = RSM_images_good_attended(tril(true(size(RSM_images_good_attended)), -1));
                vec_RSM_images_bad_attended = RSM_images_bad_attended(tril(true(size(RSM_images_bad_attended)), -1));
                vec_RSM_images_good_distracted = RSM_images_good_distracted(tril(true(size(RSM_images_good_distracted)), -1));
                vec_RSM_images_bad_distracted = RSM_images_bad_distracted(tril(true(size(RSM_images_bad_distracted)), -1));

                % Compute Spearman's rho between ERP RSMs and image RSM for each case
                all_rho_values_good_attended(participant_idx) = corr(vec_RSM_good_attended, vec_RSM_images_good_attended, 'Type', 'Spearman', 'rows', 'complete');
                all_rho_values_bad_attended(participant_idx) = corr(vec_RSM_bad_attended, vec_RSM_images_bad_attended, 'Type', 'Spearman', 'rows', 'complete');
                all_rho_values_good_distracted(participant_idx) = corr(vec_RSM_good_distracted, vec_RSM_images_good_distracted, 'Type', 'Spearman', 'rows', 'complete');
                all_rho_values_bad_distracted(participant_idx) = corr(vec_RSM_bad_distracted, vec_RSM_images_bad_distracted, 'Type', 'Spearman', 'rows', 'complete');

            end

            if (cond == 1) % attended case
                all_rho_values_good{file_idx} = all_rho_values_good_attended(6:end);
                all_rho_values_bad{file_idx} = all_rho_values_bad_attended(6:end);

                % Each column will represent a group (good attended, bad attended)
                data_to_plot = [all_rho_values_good_attended(6:end), all_rho_values_bad_attended(6:end)];

                % Create the boxplot with both sets of values next to each other
                figure;
                boxplot(data_to_plot, 'Notch', 'on', 'Labels', {'Good Attended', 'Bad Attended'});

                % Customize the plot
                title(sprintf('RSA: Good vs Bad Attended via layer %s of cluster: %d-%dms', ...
                    strrep(erase(rsm_files{file_idx}, '_Spearman.mat'), '_', '\_'), cluster_range(1), cluster_range(2)));
                ylabel('Spearman Correlation (Rho)');
                % set(gca, 'YLim', [-0.15, 0.15]);

                % Save the figure as a PNG file
                % save_filename = fullfile(save_dir, [strrep(rsm_files{file_idx}, '.mat', '_RSA.png')]);
                % saveas(gcf, save_filename);
                close(gcf);  % Close the figure after saving to free up memory
            elseif (cond == 2) % distracted case
                all_rho_values_good{file_idx} = all_rho_values_good_distracted(6:end);
                all_rho_values_bad{file_idx} = all_rho_values_bad_distracted(6:end);

                data_to_plot = [all_rho_values_good_distracted(6:end), all_rho_values_bad_distracted(6:end)];

                % Create the boxplot with both sets of values next to each other
                figure;
                boxplot(data_to_plot, 'Notch', 'on', 'Labels', {'Good Distracted', 'Bad Distracted'});

                % Customize the plot
                title(sprintf('RSA: Good vs Bad Distracted via layer %s of cluster: %d-%dms', ...
                    strrep(erase(rsm_files{file_idx}, '_Spearman.mat'), '_', '\_'), cluster_range(1), cluster_range(2)));
                ylabel('Spearman Correlation (Rho)');
                % set(gca, 'YLim', [-0.15, 0.15]);

                % Save the figure as a PNG file
                % save_filename = fullfile(save_dir, [strrep(rsm_files{file_idx}, '.mat', '_RSA.png')]);
                % saveas(gcf, save_filename);
                close(gcf);  % Close the figure after saving to free up memory
            end


            %% Performing one tailed one sample t test to test if mean value > 0 %%
            % null hypothesis: RSA values have mean equal to 0, against the alternative that the mean is greater than 0
            alpha = 0.05;
            if (cond == 1) % attended case
                [h_good_attended, p_good_attended, ~, stats_good_attended] = ttest(all_rho_values_good_attended(6:end), 0, 'Tail', 'right');
                [h_bad_attended, p_bad_attended, ~, stats_bad_attended] = ttest(all_rho_values_bad_attended(6:end), 0, 'Tail', 'right');

                % Save t-test result for Good Attended
                new_row = {
                    rsm_files(file_idx), ...
                    file_idx, ...
                    cluster_range(1), ...
                    cluster_range(2), ...
                    "attended", ...
                    "good", ...
                    stats_good_attended.tstat, ...
                    p_good_attended, ...
                    h_good_attended, ...
                    mean(all_rho_values_good_attended(6:end)), ...
                    NaN, ...
                    ""
                };
                ttest_results = [ttest_results; new_row];

                % Save t-test result for Bad Attended
                new_row = {
                    rsm_files(file_idx), ...
                    file_idx, ...
                    cluster_range(1), ...
                    cluster_range(2), ...
                    "attended", ...
                    "bad", ...
                    stats_bad_attended.tstat, ...
                    p_bad_attended, ...
                    h_bad_attended, ...
                    mean(all_rho_values_bad_attended(6:end)), ...
                    NaN, ...
                    ""
                };
                ttest_results = [ttest_results; new_row];

                p_values_all(file_idx, 1) = p_good_attended;
                p_values_all(file_idx, 2) = p_bad_attended;

            elseif (cond == 2) % distracted case
                [h_good_distracted, p_good_distracted, ~, stats_good_distracted] = ttest(all_rho_values_good_distracted(6:end), 0, 'Tail', 'right');
                [h_bad_distracted, p_bad_distracted, ~, stats_bad_distracted] = ttest(all_rho_values_bad_distracted(6:end), 0, 'Tail', 'right');
                % Save t-test result for Good Distracted
                new_row = {
                    rsm_files(file_idx), ...
                    file_idx, ...
                    cluster_range(1), ...
                    cluster_range(2), ...
                    "distracted", ...
                    "good", ...
                    stats_good_distracted.tstat, ...
                    p_good_distracted, ...
                    h_good_distracted, ...
                    mean(all_rho_values_good_distracted(6:end)), ...
                    NaN, ...
                    ""
                };
                ttest_results = [ttest_results; new_row];

                % Save t-test result for Bad Distracted
                new_row = {
                    rsm_files(file_idx), ...
                    file_idx, ...
                    cluster_range(1), ...
                    cluster_range(2), ...
                    "distracted", ...
                    "bad", ...
                    stats_bad_distracted.tstat, ...
                    p_bad_distracted, ...
                    h_bad_distracted, ...
                    mean(all_rho_values_bad_distracted(6:end)), ...
                    NaN, ...
                    ""
                };
                ttest_results = [ttest_results; new_row];

                p_values_all(file_idx, 1) = p_good_distracted;
                p_values_all(file_idx, 2) = p_bad_distracted;
            end
        end

        %% FDR correction
        [~, ~, adj_pvals_good] = fdr_by(p_values_all(:,1), 0.05, 'dep');
        [~, ~, adj_pvals_bad]  = fdr_by(p_values_all(:,2), 0.05, 'dep');


        %% Side by side boxplot (grouped by RSA layers)
        group_data = [];
        group_labels = []; % Good/Bad
        group_layer = []; % layer numbers
        for i = 1:num_layers
            n_good = length(all_rho_values_good{i});
            n_bad = length(all_rho_values_bad{i});

            group_data = [group_data; all_rho_values_good{i}; all_rho_values_bad{i}];
            group_labels = [group_labels; repmat({'Good'}, n_good, 1); repmat({'Bad'}, n_bad, 1)];
            group_layer = [group_layer; repmat(i, n_good + n_bad, 1)];
        end

        good_color = 'c'; % Cyan for Good
        bad_color = 'y';  % Yellow for Bad

        % Create the boxplot
        fig = figure;
        fig.Position = [100, 100, 100 + num_layers * 80, 800];

        boxplot(group_data, {group_layer, group_labels}, ...
            'factorseparator', 1, ...
            'labelorientation', 'inline', ...
            'notch', 'on');
        % Set the colors manually for each box based on the "Good" vs "Bad" classification
        h = findobj(gca,'Tag','Box');
        hold on;
        for i = 1:length(h)
            next_index = mod(i, length(h)) + 1;
            if mod(i, 2) == 1  % Odd indices (1, 3, 5, ...) are Good
                patch(get(h(next_index),'XData'),get(h(next_index),'YData'),good_color,'FaceAlpha',.5);
            elseif mod(i, 2) == 0  % Even indices (2, 4, 6, ...) are Bad
                patch(get(h(next_index),'XData'),get(h(next_index),'YData'),bad_color,'FaceAlpha',.5);
            end
        end

        % Set x-axis position for each box
        box_positions = [];
        for i = 1:2:length(h)  % Step by 2 to pair Good and Bad
            mean_position = mean([h(i).XData(1), h(i+1).XData(1)])+0.12; % Mean between Good and Bad
            box_positions = [box_positions, mean_position];
        end
        box_positions = sort(box_positions);

        % Put aterisk * on top of significant clusters: *** for p < 0.001,
        % ** for p < 0.01, * for p < 0.05
        for i = 1:num_layers
            fprintf('Index: %d, p1: %.4f, p2: %.4f\n', i, p_values_all(i, 1), p_values_all(i, 2));
        end
        % Add significance stars
        y_max = max(group_data); % Used to position stars above boxes
        star_offset = 0.05 * range(group_data); % Vertical offset

        start_row = height(ttest_results) - 2 * num_layers + 1;  % Starting row for this cluster
        end_row = height(ttest_results);

        for i = 1:num_layers
            % ===== Apply FDR corrected p-values =====
            p1 = adj_pvals_good(i); % Adjusted Good p-value
            p2 = adj_pvals_bad(i);  % Adjusted Bad p-value

            row_good = start_row + (i - 1) * 2;
            row_bad  = row_good + 1;

            ttest_results.FDR_pValue(row_good) = adj_pvals_good(i);
            ttest_results.FDR_Significant(row_good) = string(adj_pvals_good(i) < 0.05);

            ttest_results.FDR_pValue(row_bad) = adj_pvals_bad(i);
            ttest_results.FDR_Significant(row_bad) = string(adj_pvals_bad(i) < 0.05);

            stars1 = '';
            stars2 = '';

            % Determine stars based on p-values
            if p1 < 0.001
                stars1 = '***';
            elseif p1 < 0.01
                stars1 = '**';
            elseif p1 < 0.05
                stars1 = '*';
            end

            if p2 < 0.001
                stars2 = '***';
            elseif p2 < 0.01
                stars2 = '**';
            elseif p2 < 0.05
                stars2 = '*';
            end

            % Add text above the corresponding boxes
            if ~isempty(stars1)
                text(box_positions(i)-0.5, y_max + star_offset, stars1, ...
                    'HorizontalAlignment', 'center', 'FontSize', 15, 'FontWeight', 'bold', 'Color', 'r');
            end
            if ~isempty(stars2)
                text(box_positions(i)+0.5, y_max + star_offset, stars2, ...
                    'HorizontalAlignment', 'center', 'FontSize', 15, 'FontWeight', 'bold', 'Color', 'r');
            end
        end

        % Set xtick
        xticks(box_positions);
        xticklabels(1:num_layers);
        % Set the x-tick positions closer together by adjusting the spacing
        set(gca, 'xtick', box_positions, 'FontSize', 16, 'FontWeight', 'bold');

        % Set title, x label and y label
        t = title(sprintf('RSA Boxplots Across Layers (%s, Cluster: %d–%d ms)', ...
            upper(conditions{cond}), cluster_range(1), cluster_range(2)), 'FontSize', 22);
        t.Units = 'normalized';
        t.Position(2) = t.Position(2) + 0.03;
        ylabel('Spearman Correlation (Rho)', 'FontSize', 20);

        ax = gca;
        ax.Units = 'normalized';
        ax_pos = ax.Position;
        ax.Position = [0.07, 0.1, 0.85, 0.8];

        % Add custom x-axis label using text (placed at the bottom right)
        xlim_vals = xlim;
        ylim_vals = ylim;

        % Calculate position: center of x-axis, a bit below the lowest y tick
        x_center = mean(xlim_vals);
        y_bottom = ylim_vals(1) - 0.05 * range(ylim_vals);  % Adjust multiplier if needed

        % Add the custom x-axis label
        text(x_center, y_bottom, 'RSM Layer Number', ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', 'FontSize', 20, 'FontWeight', 'bold');
        grid on;

        % Add a legend for Good, Bad and significance stars (red)
        hold on;

        legend_handles = [ ...
            patch(NaN, NaN, good_color, 'DisplayName', 'Good'), ...
            patch(NaN, NaN, bad_color, 'DisplayName', 'Bad'), ...
        ];
        legend(legend_handles, 'Location', 'BestOutside', 'Box', 'off', 'FontSize', 20);
        legend(legend_handles, 'Location', 'BestOutside', 'Box', 'off', 'FontSize', 20);
        text(1.01, 0.86, '\color{red}*\color{black}  : p < 0.05', 'Units', 'normalized', ...
            'FontSize', 18, 'FontWeight', 'bold', 'FontName', 'Courier');

        text(1.01, 0.82, '\color{red}**\color{black} : p < 0.01', 'Units', 'normalized', ...
            'FontSize', 18, 'FontWeight', 'bold', 'FontName', 'Courier');

        text(1.01, 0.78, '\color{red}***\color{black}: p < 0.001', 'Units', 'normalized', ...
            'FontSize', 18, 'FontWeight', 'bold', 'FontName', 'Courier');

        % Save the figure as a .png file
        filename = sprintf('%s_Cluster_%d-%d_ms.png', upper(conditions{cond}), cluster_range(1), cluster_range(2));
        savefile = fullfile(result_dir, filename);

        % Define dynamic figure size
        saveas(fig, savefile);
        close(gcf);
    end
end

% Save t-test results to CSV file
writetable(ttest_results, 'RSA_ttest_results_ResNet18_Places365_Parallel_Normalization_FDRcorrected.csv');

disp('All t-test results saved to .csv!');

% Shut down parallel pool
delete(gcp('nocreate'));

% Display total time taken
total_time = toc(overall_timer);
fprintf('Total time taken for full RSA computation: %.2f seconds (%.2f minutes)\n', total_time, total_time/60);

function [RSM_matrices, bin_mapping] = calculate_ERP_RSM(participant, cluster_range)
    disp(["Cluster range: ", num2str(cluster_range(1)), '-', num2str(cluster_range(2))]);
    % Path to individual ERP (Replace with your own path)
    erp_folder = 'D:\Oulun\Summer Internship\N300 1\ERP_real_world(8)';
    participant_file = sprintf('S%d.erp', participant);
    ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);

    % Identify non-empty bins
    non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
    num_conditions = length(non_empty_bins);  % Number of non-empty bins

    % Define the range of channels to use (4 to 29)
    selected_channels = 4:29;  % Indices of the channels to include (26 channels)

    % Save bin mapping for later interpretation
    bin_mapping = non_empty_bins;  % Map reduced RSM indices to original bin numbers
    disp(['Participant: S' num2str(participant) ', Non-empty bins: ' num2str(num_conditions)]);

    % Access the ERP data (30 electrodes x 175 time points x non-empty bins)
    % Only use the selected channels
    data = ERP.bindata(selected_channels, :, non_empty_bins);  % Dimensions: [26 x 175 x non-empty bins]
    disp(['Participant: S' num2str(participant) ', Dimension of data: ', num2str(size(data))]);


    % Find the indices corresponding to the cluster range
    time_values = -100:4:596;
    time_indices = time_values >= cluster_range(1) & time_values < cluster_range(2);

    % Initialize normalized data container
    normalized_data = zeros(length(selected_channels), sum(time_indices), length(non_empty_bins));

    % Normalize each epoch (bin) across channels before averaging
    for b = 1:length(non_empty_bins)
        epoch = data(:, time_indices, b);  % [channels x time]
        norm_epoch = zscore(epoch, 0, 1);  % normalize across channels (dim 1) for each time point
        normalized_data(:, :, b) = norm_epoch;
    end

    % Average ERP data across the selected time range
    % disp(['Size of avg_ERP before: ', num2str(size(data(:, time_indices, :)))]);
    avg_ERP = mean(normalized_data, 2);  % Result: [26 electrodes x 1 x num_conditions]
    avg_ERP = squeeze(avg_ERP);  % Remove dimension of length 1 -> [26 electrodes x num_conditions]

    % Normalize each condition vector (z-score across channels)
    avg_ERP = zscore(avg_ERP, 0, 1);

    % Compute the Spearman correlation across conditions
    RSM_matrices = corr(avg_ERP, 'Type', 'Spearman');  % Correlation matrix
end

function result = FindIndinces(bin_mapping, first, last)
    i = find(bin_mapping >= first, 1, 'first');
    j = find(bin_mapping <= last, 1, 'last');
    result = i:j;
end

function [h, crit_p, adj_p] = fdr_by(pvals, q, method, report)
% BH ('pdep') or BY ('dep') FDR controlling procedure.

    if nargin < 2, q = 0.05; end
    if nargin < 3, method = 'dep'; end
    if nargin < 4, report = 'no'; end
    if ~strcmpi(method, 'dep')
        error('Project standard is Benjamini-Yekutieli; method must be ''dep''.');
    end

    pvals = pvals(:);
    if isempty(pvals) || any(~isfinite(pvals)) || any(pvals < 0 | pvals > 1)
        error('pvals must be a non-empty vector of finite values in [0, 1].');
    end

    V = numel(pvals);
    [sorted_p, sort_ids] = sort(pvals);

    if strcmpi(method, 'pdep')
        c_m = 1;                       % BH: independence/positive dependence
    elseif strcmpi(method, 'dep')
        c_m = sum(1 ./ (1:V));         % BY: arbitrary dependence
    else
        error('Method must be ''pdep'' (BH) or ''dep'' (BY).');
    end
    ranks = (1:V)';
    thresh = ranks / V * q / c_m;

    max_id = find(sorted_p <= thresh, 1, 'last');

    if isempty(max_id)
        crit_p = 0;
    else
        crit_p = sorted_p(max_id);
    end
    h = pvals <= crit_p;

    raw_adj = sorted_p .* V .* c_m ./ ranks;
    adj_p_sorted = min(1, cummin(raw_adj, 'reverse'));
    adj_p = zeros(V, 1);
    adj_p(sort_ids) = adj_p_sorted;

    if strcmpi(report, 'yes')
        if strcmpi(method, 'dep'), method_label = 'BY'; else, method_label = 'BH'; end
        fprintf('FDR-%s threshold: %.4f\n', method_label, crit_p);
        fprintf('Significant: %d of %d\n', sum(h), V);
    end
end
