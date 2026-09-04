% Resolve inputs and outputs from this script's location so the script does
% not depend on the current MATLAB working directory.
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
project_root = fileparts(fileparts(fileparts(repo_dir)));
erp_folder = fullfile(project_root, 'ERP_real_world(8)');
output_folder = fullfile(repo_dir, 'RSA_Outputs', 'Searchlight', 'RSM_Output');

% Create the output folder if it does not exist
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

% List of participants
num_participants = 39;

% Define the range of channels to use (4 to 29)
selected_channels = 4:29;  % Indices of the channels to include (26 channels)

% List of clusters
clusters.attended = [184 232; 256 300; 344 528];
clusters.distracted = [60 84; 188 220; 284 312; 364 416; 424 464; 500 536];

conditions = {'attended', 'distracted'};
for cond = 1:length(conditions)
    cluster_list = clusters.(conditions{cond});  % Get the cluster list
    % Loop through each cluster
    for cluster_idx = 1:size(cluster_list, 1)
        cluster_range = cluster_list(cluster_idx, :);
        num_timepoints = round((cluster_range(2) - cluster_range(1)) / 4);  % Compute timepoint step
        disp(['Processing ', conditions{cond}, ' Cluster ', num2str(cluster_idx), ...
              ' (', num2str(cluster_range(1)), '-', num2str(cluster_range(2)), ' ms, Step: ', num2str(num_timepoints), ' ms)']);

        % Loop through each participant
        for participant = 1:num_participants
            % Load the ERP file for the participant
            participant_file = sprintf('S%d.erp', participant);
            filepath = fullfile(erp_folder, participant_file);
            ERP = pop_loaderp('filename', participant_file, 'filepath', erp_folder);

            % Identify non-empty bins
            non_empty_bins = find(arrayfun(@(x) any(ERP.bindata(:, :, x) ~= 0, 'all'), 1:ERP.nbin));
            num_conditions = length(non_empty_bins);  % Number of non-empty bins

            % Save bin mapping for later interpretation
            bin_mapping = non_empty_bins;  % Map reduced RSM indices to original bin numbers
            disp(['Participant: S' num2str(participant) ', Non-empty bins: ' num2str(num_conditions)]);

            % Extract relevant dimensions
            num_electrodes = length(selected_channels);  % Number of selected electrodes
            num_timepoints = ERP.pnts;         % Number of time points
            % disp(num_timepoints);

            % Access the ERP data (30 electrodes x 175 time points x non-empty bins)
            % Only use the selected channels
            data = ERP.bindata(selected_channels, :, non_empty_bins);  % Dimensions: [26 x 175 x non-empty bins]
            disp(['Participant: S' num2str(participant) ', Dimension of data: ', num2str(size(data))]);

            % Find time indices corresponding to the cluster time range
            time_indices = find(ERP.times >= cluster_range(1) & ERP.times <= cluster_range(2));
            step_indices = time_indices(1:num_timepoints:end);  % Select timepoints using step

            if isempty(step_indices)
                warning(['No matching time indices found for ', num2str(cluster_range)]);
                continue;
            end

            % Average ERP data across the selected time range
            avg_ERP = mean(data(:, step_indices, :), 2);  % Result: [26 electrodes x 1 x num_conditions]
            avg_ERP = squeeze(avg_ERP);  % Remove singleton dimension -> [26 electrodes x num_conditions]

            % Compute the Spearman correlation across conditions
            RSM_matrix = corr(avg_ERP, 'Type', 'Spearman');  % Correlation matrix
            disp(RSM_matrix);
            % Create output folders
            cluster_folder = fullfile(output_folder, conditions{cond}, sprintf('Cluster_%d', cluster_idx));
            if ~exist(cluster_folder, 'dir')
                mkdir(cluster_folder);
            end

            % Save the RSM matrix
            mat_file_path = fullfile(cluster_folder, sprintf('RSM_S%d.mat', participant));
            save(mat_file_path, 'RSM_matrix', 'bin_mapping');

            % Plot the RSM
            figure('Visible', 'off');
            imagesc(RSM_matrix);  % Display the RSM
            colorbar;  % Add a colorbar
            title(['RSM for S' num2str(participant) ' - ', conditions{cond}, ' Cluster ', num2str(cluster_idx)]);
            xlabel('Event number');
            ylabel('Event number');
            axis square;  % Ensure square plot

            % Save the figure
            saveas(gcf, fullfile(cluster_folder, sprintf('RSM_S%d.png', participant)));

            % Close the figure to prevent too many open windows
            close;

            disp(['RSM computed and saved for participant S' num2str(participant) ...
                  ', ', conditions{cond}, ' Cluster ', num2str(cluster_idx)]);
        end
    end
end

disp('All participants processed and RSM data saved.');
