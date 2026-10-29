%% Publication-quality grand-average ERP waveforms at representative electrodes
% This script:
%   1) finds a 1440-bin grand-average ERPLAB ERPset,
%   2) infers the four condition bin groups from verified metadata,
%   3) averages stimulus-specific bins within each condition, and
%   4) adds a scalp-location map highlighting the selected electrodes, and
%   5) exports one combined figure as PDF (and optionally PNG).
%
% Run from MATLAB R2023a. Paths are resolved from this file's repository.

clearvars;
close all;
clc;

%% User options
% Leave empty to search automatically. To force a file, supply its full path.
erp_file = "";

% Manual fallback ONLY. These are used only when labels cannot be inferred
% from ERP.bindescr or nearby bin metadata. Under this fallback convention,
% attended bins use IDs 1:720 and distracted bins are the same IDs + 720.
good_ids = [];
bad_ids  = [];
manual_condition_offset = 720;

export_png = true;

%% Locate project and load a grand-average ERPset
script_path = mfilename('fullpath');
if isempty(script_path)
    script_dir = pwd;
else
    script_dir = fileparts(script_path);
end
repo_root = fileparts(script_dir);
project_root = fileparts(fileparts(fileparts(repo_root)));

[ERP, erp_file] = locate_and_load_grand_average(erp_file, project_root);
fprintf('\nLoaded grand-average ERPset:\n  %s\n', erp_file);

required_fields = {'bindata', 'times'};
for k = 1:numel(required_fields)
    assert(isfield(ERP, required_fields{k}), ...
        'ERPset is missing the required field ERP.%s.', required_fields{k});
end

times = double(ERP.times(:)');
if isfield(ERP, 'nbin') && ~isempty(ERP.nbin)
    n_bins = double(ERP.nbin);
elseif isfield(ERP, 'bindescr')
    n_bins = numel(ERP.bindescr);
else
    error('Cannot determine the number of bins (ERP.nbin is missing).');
end

if n_bins ~= 1440
    error('Expected a stimulus-specific 1440-bin ERPset, but loaded %d bins.', n_bins);
end

if isfield(ERP, 'nchan') && ~isempty(ERP.nchan)
    n_channels_hint = double(ERP.nchan);
elseif isfield(ERP, 'chanlocs')
    n_channels_hint = numel(ERP.chanlocs);
else
    n_channels_hint = [];
end

[erp_data, original_dimension_order] = standardize_bindata( ...
    ERP.bindata, numel(times), n_bins, n_channels_hint);
fprintf('ERP.bindata input size: %s\n', mat2str(size(ERP.bindata)));
fprintf('Detected dimension order: %s\n', original_dimension_order);
fprintf('Standardized data size [channels x timepoints x bins]: %s\n', ...
    mat2str(size(erp_data)));
fprintf('Time range: %.0f to %.0f ms (%d samples)\n', ...
    times(1), times(end), numel(times));

%% Infer good/bad and attended/distracted bins from metadata
metadata_files = find_metadata_files(project_root, fileparts(erp_file));
[condition_bins, metadata_source] = infer_condition_bins(ERP, metadata_files, n_bins);

if isempty(fieldnames(condition_bins))
    if ~isempty(good_ids) || ~isempty(bad_ids)
        condition_bins = construct_manual_groups( ...
            good_ids, bad_ids, manual_condition_offset, n_bins);
        metadata_source = sprintf('manual good_ids/bad_ids with offset %d', ...
            manual_condition_offset);
        warning('Using manually supplied good_ids and bad_ids; verify them before publication.');
    else
        print_metadata_diagnostics(ERP, metadata_files);
        error(['Good/bad bins could not be inferred reliably. Edit good_ids and bad_ids ' ...
            'near the top of %s, then rerun. No figure was produced.'], mfilename);
    end
end

validate_condition_groups(condition_bins, n_bins);
fprintf('\nCondition mapping source:\n  %s\n', metadata_source);

condition_fields = {'good_attended', 'bad_attended', ...
                    'good_distracted', 'bad_distracted'};
condition_names = {'Good attended', 'Bad attended', ...
                   'Good distracted', 'Bad distracted'};
for c = 1:numel(condition_fields)
    bins = condition_bins.(condition_fields{c});
    fprintf('  %-17s %s\n', [condition_names{c} ':'], describe_bins(bins));
end

% The checked-in descriptor may disagree with a presumed 1:720 attended /
% 721:1440 distracted split. Report this explicitly instead of silently
% overriding verified labels.
attended_detected = [condition_bins.good_attended, condition_bins.bad_attended];
distracted_detected = [condition_bins.good_distracted, condition_bins.bad_distracted];
matches_half_split = all(attended_detected >= 1 & attended_detected <= 720) && ...
                     all(distracted_detected >= 721 & distracted_detected <= 1440);
if ~matches_half_split
    warning(['Verified metadata does not match the assumed 1:720 attended / ' ...
        '721:1440 distracted split. The verified metadata mapping is being used.']);
end

%% Resolve representative electrode labels
% Prefer the expected indices, but fall back to case-insensitive label
% matching when an ERPset uses a different channel order.
% Plot order defines the requested 2-by-4 layout:
% top row (left hemisphere), then bottom row (right hemisphere).
expected_indices = [7, 11, 15, 23, 8, 12, 16, 24];
expected_labels = {'LMPf', 'LMFr', 'LMCe', 'LDPa', ...
                   'RMPf', 'RMFr', 'RMCe', 'RDPa'};
actual_labels = get_channel_labels(ERP, size(erp_data, 1));
[channel_indices, channel_resolution] = resolve_selected_channels( ...
    actual_labels, expected_indices, expected_labels, size(erp_data, 1));
subplot_titles = expected_labels;
for e = 1:numel(channel_indices)
    channel_index = channel_indices(e);
    actual_label = actual_labels{channel_index};
    fprintf('%s channel %2d = %s\n', channel_resolution{e}, channel_index, actual_label);
end

%% Average stimulus-specific bins within each of the four conditions
% Entirely zero/non-finite bins are treated as absent rather than as 0-uV data.
nonempty_bins = squeeze(any(any(isfinite(erp_data) & erp_data ~= 0, 1), 2));
nonempty_bins = logical(nonempty_bins(:)');

n_electrodes = numel(channel_indices);
n_conditions = numel(condition_fields);
waveforms = nan(n_electrodes, n_conditions, numel(times));

for c = 1:n_conditions
    requested_bins = condition_bins.(condition_fields{c});
    bins_to_average = requested_bins(nonempty_bins(requested_bins));
    n_removed = numel(requested_bins) - numel(bins_to_average);
    if n_removed > 0
        warning('%s: excluded %d wholly empty bins before averaging.', ...
            condition_names{c}, n_removed);
    end
    if isempty(bins_to_average)
        error('%s has no non-empty bins to average.', condition_names{c});
    end

    for e = 1:n_electrodes
        channel_index = channel_indices(e);
        condition_data = erp_data(channel_index, :, bins_to_average);
        waveforms(e, c, :) = reshape(mean(condition_data, 3, 'omitnan'), 1, 1, []);
    end
end

if ~any(isfinite(waveforms(:)))
    error('All computed waveforms are non-finite; inspect ERP.bindata and bin mapping.');
end

%% Create one combined publication-quality figure
finite_amplitudes = waveforms(isfinite(waveforms));
y_min = min([finite_amplitudes(:); 0]);
y_max = max([finite_amplitudes(:); 0]);
y_span = y_max - y_min;
if y_span == 0
    y_span = 1;
end
shared_ylim = [y_min - 0.08*y_span, y_max + 0.08*y_span];

% Color-blind-friendly colors plus four distinct line styles for print.
line_colors = [0.0000 0.4470 0.6980; ... % blue
               0.8350 0.3690 0.0000; ... % vermillion
               0.0000 0.6190 0.4510; ... % green
               0.5800 0.4040 0.7410];    % purple
line_styles = {'-', '--', '-.', ':'};
shade_colors = [0.82 0.88 0.94; 0.94 0.86 0.74];
rsa_windows = [80 220; 250 350];

fig = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [1.0 1.5 30.0 14.5]);

% Manual axes positions keep the 2-by-4 ERP grid at about 73% of the width
% and the scalp map at about 20%. Direct figure children export reliably.
erp_axes_positions = [0.045 0.590 0.155 0.290; ... % LMPf
                      0.225 0.590 0.155 0.290; ... % LMFr
                      0.405 0.590 0.155 0.290; ... % LMCe
                      0.585 0.590 0.155 0.290; ... % LDPa
                      0.045 0.200 0.155 0.290; ... % RMPf
                      0.225 0.200 0.155 0.290; ... % RMFr
                      0.405 0.200 0.155 0.290; ... % RMCe
                      0.585 0.200 0.155 0.290];    % RDPa
n_erp_columns = 4;
axes_handles = gobjects(1, n_electrodes);
legend_handles = gobjects(1, n_conditions);

for e = 1:n_electrodes
    ax = axes(fig, 'Units', 'normalized', 'Position', erp_axes_positions(e, :));
    axes_handles(e) = ax;
    hold(ax, 'on');

    for w = 1:size(rsa_windows, 1)
        x1 = max(times(1), rsa_windows(w, 1));
        x2 = min(times(end), rsa_windows(w, 2));
        if x1 < x2
            patch(ax, [x1 x2 x2 x1], ...
                [shared_ylim(1) shared_ylim(1) shared_ylim(2) shared_ylim(2)], ...
                shade_colors(w, :), 'EdgeColor', 'none', 'FaceAlpha', 0.28, ...
                'HandleVisibility', 'off');
        end
    end

    yline(ax, 0, '-', 'Color', [0.55 0.55 0.55], 'LineWidth', 0.8, ...
        'HandleVisibility', 'off');
    xline(ax, 0, '-', 'Color', [0.15 0.15 0.15], 'LineWidth', 1.0, ...
        'HandleVisibility', 'off');

    for c = 1:n_conditions
        h = plot(ax, times, squeeze(waveforms(e, c, :)), ...
            'Color', line_colors(c, :), 'LineStyle', line_styles{c}, ...
            'LineWidth', 1.65);
        if e == 1
            legend_handles(c) = h;
        end
    end

    xlim(ax, [times(1), times(end)]);
    xticks(ax, [-100 0 200 400 596]);
    ylim(ax, shared_ylim);
    title(ax, subplot_titles{e}, 'FontWeight', 'bold');
    grid(ax, 'on');
    ax.GridAlpha = 0.12;
    ax.MinorGridAlpha = 0.08;
    ax.Box = 'off';
    ax.TickDir = 'out';
    ax.LineWidth = 0.8;
    ax.FontName = 'Arial';
    ax.FontSize = 9;
    if e > n_erp_columns
        xlabel(ax, 'Time (ms)', 'FontName', 'Arial', 'FontSize', 10);
    end
    if mod(e - 1, n_erp_columns) == 0
        ylabel(ax, 'Amplitude (\muV)', 'FontName', 'Arial', 'FontSize', 10);
    end
    hold(ax, 'off');
end

legend_handle = legend(axes_handles(1), legend_handles, condition_names, ...
    'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off', ...
    'FontName', 'Arial', 'FontSize', 9);
legend_handle.Units = 'normalized';
legend_handle.Position = [0.205 0.045 0.375 0.070];

% Draw the electrode-location map in the right panel. This is a location
% diagram only: no interpolated values and no topographic heatmap.
map_ax = axes(fig, 'Units', 'normalized', 'Position', [0.775 0.245 0.205 0.560]);
plot_channel_location_map(map_ax, ERP, channel_indices, expected_labels);

annotation(fig, 'textbox', [0.03 0.935 0.94 0.05], ...
    'String', 'Grand-average ERP waveforms at representative bilateral electrodes', ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'EdgeColor', 'none', 'FontName', 'Arial', 'FontSize', 13, ...
    'FontWeight', 'bold');

%% Export figure
output_dir = fullfile(repo_root, 'Figures', 'Result');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

pdf_file = fullfile(output_dir, 'ERP_representative_waveforms_with_channels.pdf');
exportgraphics(fig, pdf_file, 'ContentType', 'vector', 'BackgroundColor', 'white');
fprintf('\nSaved PDF:\n  %s\n', pdf_file);

if export_png
    png_file = fullfile(output_dir, 'ERP_representative_waveforms_with_channels.png');
    exportgraphics(fig, png_file, 'Resolution', 600, 'BackgroundColor', 'white');
    fprintf('Saved PNG:\n  %s\n', png_file);
end

%% Local functions
function [ERP, selected_file] = locate_and_load_grand_average(explicit_file, project_root)
    if strlength(string(explicit_file)) > 0
        selected_file = char(explicit_file);
        assert(isfile(selected_file), 'Specified ERP file does not exist: %s', selected_file);
        ERP = load_erp_struct(selected_file);
        assert(get_nbin(ERP) == 1440, ...
            'Specified ERP file must have 1440 bins; found %d.', get_nbin(ERP));
        return;
    end

    candidates = dir(fullfile(project_root, '**', '*.erp'));
    if isempty(candidates)
        error('No .erp files were found recursively under %s.', project_root);
    end

    scores = zeros(numel(candidates), 1);
    for k = 1:numel(candidates)
        full_name = lower(fullfile(candidates(k).folder, candidates(k).name));
        base_name = lower(candidates(k).name);
        scores(k) = 0;
        if contains(base_name, 'grand'), scores(k) = scores(k) + 1000; end
        if contains(base_name, 'averag'), scores(k) = scores(k) + 400; end
        if contains(full_name, [filesep 'erp_real_world(8)' filesep])
            scores(k) = scores(k) + 500;
        elseif contains(full_name, 'real_world')
            scores(k) = scores(k) + 200;
        end
        if contains(full_name, 'real_world_averaged')
            scores(k) = scores(k) - 250; % often a condition-collapsed 4-bin ERPset
        end
        if ~isempty(regexp(base_name, '^s\d+\.erp$', 'once'))
            scores(k) = scores(k) - 2000; % participant file, never preferred
        end
    end

    [~, order] = sort(scores, 'descend');
    load_errors = strings(0, 1);
    for idx = order(:)'
        candidate_file = fullfile(candidates(idx).folder, candidates(idx).name);
        try
            candidate_erp = load_erp_struct(candidate_file);
            candidate_nbin = get_nbin(candidate_erp);
            if candidate_nbin == 1440
                ERP = candidate_erp;
                selected_file = candidate_file;
                return;
            end
            fprintf('Skipping grand-average candidate with %d bins: %s\n', ...
                candidate_nbin, candidate_file);
        catch ME
            load_errors(end+1) = string(candidate_file) + ": " + string(ME.message); %#ok<AGROW>
        end
    end

    fprintf(2, 'No usable 1440-bin grand-average ERPset was found.\n');
    for k = 1:min(10, numel(load_errors))
        fprintf(2, '  %s\n', load_errors(k));
    end
    error('Set erp_file near the top of the script to a valid grand-average .erp file.');
end

function ERP = load_erp_struct(erp_file)
    % ERPLAB .erp files are MATLAB MAT-files. Direct loading avoids GUI state.
    loaded = load(erp_file, '-mat');
    if isfield(loaded, 'ERP') && isstruct(loaded.ERP)
        ERP = loaded.ERP;
        return;
    end

    names = fieldnames(loaded);
    for k = 1:numel(names)
        value = loaded.(names{k});
        if isstruct(value) && isfield(value, 'bindata') && isfield(value, 'times')
            ERP = value;
            return;
        end
    end
    error('No ERPLAB ERP structure was found inside %s.', erp_file);
end

function n_bins = get_nbin(ERP)
    if isfield(ERP, 'nbin') && ~isempty(ERP.nbin)
        n_bins = double(ERP.nbin);
    elseif isfield(ERP, 'bindescr')
        n_bins = numel(ERP.bindescr);
    else
        n_bins = NaN;
    end
end

function [data, description] = standardize_bindata(data, n_times, n_bins, n_channels)
    data = squeeze(data);
    if ndims(data) ~= 3
        error('ERP.bindata must be 3-D for a grand average; found size %s.', mat2str(size(data)));
    end

    dimensions = size(data);
    time_candidates = find(dimensions == n_times);
    bin_candidates = find(dimensions == n_bins);
    solutions = [];
    for time_dim = time_candidates
        for bin_dim = bin_candidates
            if time_dim == bin_dim, continue; end
            channel_dim = setdiff(1:3, [time_dim, bin_dim]);
            if isempty(n_channels) || dimensions(channel_dim) == n_channels
                solutions(end+1, :) = [channel_dim, time_dim, bin_dim]; %#ok<AGROW>
            end
        end
    end

    if size(solutions, 1) ~= 1
        error(['Could not uniquely identify channel/time/bin dimensions from size %s, ' ...
            '%d time samples, and %d bins.'], mat2str(dimensions), n_times, n_bins);
    end

    order = solutions(1, :);
    labels = {'channels', 'timepoints', 'bins'};
    original_labels = cell(1, 3);
    for standardized_dim = 1:3
        original_labels{order(standardized_dim)} = labels{standardized_dim};
    end
    description = strjoin(original_labels, ' x ');
    data = permute(data, order);
end

function files = find_metadata_files(project_root, erp_folder)
    extensions = {'*.txt', '*.csv', '*.tsv', '*.mat'};
    files = strings(0, 1);
    for e = 1:numel(extensions)
        listing = dir(fullfile(project_root, '**', extensions{e}));
        for k = 1:numel(listing)
            candidate = string(fullfile(listing(k).folder, listing(k).name));
            lower_candidate = lower(candidate);
            if contains(lower_candidate, 'bin') || contains(lower_candidate, 'descriptor') || ...
                    contains(lower_candidate, 'stim') || contains(lower_candidate, 'label') || ...
                    contains(lower_candidate, [filesep 'behavioral' filesep])
                files(end+1, 1) = candidate; %#ok<AGROW>
            end
        end
    end
    files = unique(files, 'stable');

    % Prioritize an exact bin_descriptor file, then files near the ERPset.
    scores = zeros(numel(files), 1);
    for k = 1:numel(files)
        [folder, name, ext] = fileparts(files(k));
        lower_name = lower(name + ext);
        if strcmpi(lower_name, 'bin_descriptor.txt'), scores(k) = scores(k) + 100; end
        if contains(lower_name, 'descriptor'), scores(k) = scores(k) + 50; end
        if contains(lower_name, 'binlist'), scores(k) = scores(k) + 30; end
        if strcmpi(char(folder), erp_folder), scores(k) = scores(k) + 20; end
    end
    [~, order] = sort(scores, 'descend');
    files = files(order);
end

function [groups, source] = infer_condition_bins(ERP, metadata_files, n_bins)
    groups = struct();
    source = '';

    % First check whether each ERP bin description directly names a condition.
    descriptions = get_bin_descriptions(ERP);
    direct_groups = groups_from_bin_descriptions(descriptions);
    if has_all_conditions(direct_groups)
        groups = direct_groups;
        source = 'ERP.bindescr';
        return;
    end

    % Then parse ERPLAB bin-definition text files, including bin_descriptor.txt.
    for k = 1:numel(metadata_files)
        metadata_file = char(metadata_files(k));
        [~, ~, ext] = fileparts(metadata_file);
        if ~strcmpi(ext, '.txt'), continue; end
        try
            text = fileread(metadata_file);
        catch
            continue;
        end
        event_groups = parse_erplab_bin_definition(text);
        if ~has_all_conditions(event_groups), continue; end

        [mapped_groups, ok] = event_codes_to_erp_bins(event_groups, descriptions, n_bins);
        if ok
            groups = mapped_groups;
            source = metadata_file;
            return;
        end
    end
end

function descriptions = get_bin_descriptions(ERP)
    if ~isfield(ERP, 'bindescr') || isempty(ERP.bindescr)
        descriptions = strings(0, 1);
        return;
    end
    raw = ERP.bindescr;
    if ischar(raw)
        descriptions = string(cellstr(raw));
    elseif iscell(raw)
        descriptions = string(raw(:));
    else
        descriptions = string(raw(:));
    end
end

function groups = groups_from_bin_descriptions(descriptions)
    groups = empty_groups();
    for bin_index = 1:numel(descriptions)
        field = classify_condition(descriptions(bin_index));
        if strlength(field) > 0
            groups.(char(field))(end+1) = bin_index;
        end
    end
end

function groups = parse_erplab_bin_definition(text)
    groups = empty_groups();
    expression = ['(?m)^[ \t]*bin[ \t]+\d+[^\r\n]*\r?\n' ...
                  '[ \t]*([^\r\n]+)\r?\n[ \t]*\.\{([^}]*)\}'];
    tokens = regexp(text, expression, 'tokens');
    for k = 1:numel(tokens)
        description = string(strtrim(tokens{k}{1}));
        field = classify_condition(description);
        if strlength(field) == 0, continue; end
        number_text = regexp(tokens{k}{2}, '\d+', 'match');
        event_codes = str2double(number_text);
        groups.(char(field)) = unique([groups.(char(field)), event_codes], 'stable');
    end
end

function field = classify_condition(description)
    description = lower(char(description));
    is_good = ~isempty(regexp(description, '\<good\>', 'once'));
    is_bad = ~isempty(regexp(description, '\<bad\>', 'once'));
    is_attended = ~isempty(regexp(description, '\<attended\>', 'once'));
    is_distracted = ~isempty(regexp(description, '\<distracted\>', 'once'));
    field = "";
    if is_good && is_attended
        field = "good_attended";
    elseif is_bad && is_attended
        field = "bad_attended";
    elseif is_good && is_distracted
        field = "good_distracted";
    elseif is_bad && is_distracted
        field = "bad_distracted";
    end
end

function [mapped, ok] = event_codes_to_erp_bins(event_groups, descriptions, n_bins)
    mapped = empty_groups();
    ok = false;
    event_code_for_bin = nan(1, n_bins);
    for bin_index = 1:min(n_bins, numel(descriptions))
        token = regexpi(char(descriptions(bin_index)), ...
            '\<event\>[ \t]*[:#-]?[ \t]*(\d+)', 'tokens', 'once');
        if ~isempty(token)
            event_code_for_bin(bin_index) = str2double(token{1});
        end
    end

    fields = fieldnames(event_groups);
    for k = 1:numel(fields)
        event_codes = event_groups.(fields{k});
        [found, bin_indices] = ismember(event_codes, event_code_for_bin);
        if ~all(found) || numel(unique(bin_indices)) ~= numel(bin_indices)
            return;
        end
        mapped.(fields{k}) = bin_indices;
    end
    ok = has_all_conditions(mapped);
end

function groups = construct_manual_groups(good_ids, bad_ids, offset, n_bins)
    if isempty(good_ids) || isempty(bad_ids)
        error('Both good_ids and bad_ids must be supplied for the manual fallback.');
    end
    good_ids = unique(double(good_ids(:)'));
    bad_ids = unique(double(bad_ids(:)'));
    if any(mod([good_ids bad_ids], 1) ~= 0) || ...
            any([good_ids bad_ids] < 1) || any([good_ids bad_ids] > offset)
        error('Manual good_ids and bad_ids must be integer stimulus IDs from 1 to %d.', offset);
    end
    if ~isempty(intersect(good_ids, bad_ids))
        error('Manual good_ids and bad_ids overlap.');
    end
    groups = struct( ...
        'good_attended', good_ids, ...
        'bad_attended', bad_ids, ...
        'good_distracted', good_ids + offset, ...
        'bad_distracted', bad_ids + offset);
    validate_condition_groups(groups, n_bins);
end

function validate_condition_groups(groups, n_bins)
    fields = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
    all_bins = [];
    for k = 1:numel(fields)
        if ~isfield(groups, fields{k}) || isempty(groups.(fields{k}))
            error('Condition group %s is missing or empty.', fields{k});
        end
        bins = double(groups.(fields{k})(:))';
        if any(~isfinite(bins)) || any(mod(bins, 1) ~= 0) || ...
                any(bins < 1) || any(bins > n_bins)
            error('Condition group %s contains invalid bin indices.', fields{k});
        end
        if numel(unique(bins)) ~= numel(bins)
            error('Condition group %s contains duplicate bins.', fields{k});
        end
        all_bins = [all_bins, bins]; %#ok<AGROW>
    end
    if numel(unique(all_bins)) ~= numel(all_bins)
        error('The four inferred condition groups overlap.');
    end
end

function tf = has_all_conditions(groups)
    fields = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
    tf = all(isfield(groups, fields));
    if tf
        tf = all(cellfun(@(f) ~isempty(groups.(f)), fields));
    end
end

function groups = empty_groups()
    groups = struct('good_attended', [], 'bad_attended', [], ...
        'good_distracted', [], 'bad_distracted', []);
end

function [indices, resolution] = resolve_selected_channels( ...
        actual_labels, expected_indices, expected_labels, n_channels)
    indices = nan(size(expected_indices));
    resolution = repmat({''}, size(expected_indices));
    normalized_actual = lower(strtrim(string(actual_labels)));

    for k = 1:numel(expected_labels)
        expected_label = string(expected_labels{k});
        expected_index = expected_indices(k);
        index_matches = expected_index <= n_channels && ...
            strcmpi(strtrim(actual_labels{expected_index}), expected_label);

        if index_matches
            indices(k) = expected_index;
            resolution{k} = 'Verified';
            continue;
        end

        label_matches = find(normalized_actual == lower(strtrim(expected_label)));
        if isempty(label_matches)
            error(['Expected electrode "%s" was not found in ERP.chanlocs.labels. ' ...
                'Expected index was %d.'], expected_label, expected_index);
        elseif numel(label_matches) > 1
            error('Electrode label "%s" occurs at multiple channel indices: %s.', ...
                expected_label, mat2str(label_matches));
        end

        indices(k) = label_matches;
        resolution{k} = 'Matched by label';
        warning('Expected %s at channel %d, but found it at channel %d; using the label match.', ...
            expected_label, expected_index, label_matches);
    end

    if numel(unique(indices)) ~= numel(indices)
        error('Selected electrode labels resolved to duplicate channel indices.');
    end
end

function labels = get_channel_labels(ERP, n_channels)
    labels = repmat({''}, 1, n_channels);
    if ~isfield(ERP, 'chanlocs') || isempty(ERP.chanlocs), return; end
    for k = 1:min(n_channels, numel(ERP.chanlocs))
        if isfield(ERP.chanlocs(k), 'labels') && ~isempty(ERP.chanlocs(k).labels)
            labels{k} = char(string(ERP.chanlocs(k).labels));
        end
    end
end

function plot_channel_location_map(ax, ERP, selected_indices, selected_labels)
    if ~isfield(ERP, 'chanlocs') || isempty(ERP.chanlocs)
        error('ERP.chanlocs is required to draw the channel-location map.');
    end

    chanlocs = ERP.chanlocs;
    n_channels = numel(chanlocs);
    all_labels = get_channel_labels(ERP, n_channels);
    theta = nan(1, n_channels);
    radius = nan(1, n_channels);
    cartesian_x = nan(1, n_channels);
    cartesian_y = nan(1, n_channels);

    for k = 1:n_channels
        theta(k) = chanloc_value(chanlocs(k), 'theta');
        radius(k) = chanloc_value(chanlocs(k), 'radius');
        cartesian_x(k) = chanloc_value(chanlocs(k), 'X');
        cartesian_y(k) = chanloc_value(chanlocs(k), 'Y');
    end

    polar_valid = isfinite(theta) & isfinite(radius);
    if all(polar_valid(selected_indices)) && nnz(polar_valid) >= 3
        % EEGLAB polar convention requested for this project: theta is in
        % degrees, zero is anterior, and positive screen y points anteriorly.
        map_x = radius .* sind(theta);
        map_y = radius .* cosd(theta);
        coordinate_source = 'EEGLAB theta/radius';
    else
        cartesian_valid = isfinite(cartesian_x) & isfinite(cartesian_y);
        if ~all(cartesian_valid(selected_indices)) || nnz(cartesian_valid) < 3
            error(['Neither theta/radius nor X/Y coordinates are available for all ' ...
                'selected electrodes in ERP.chanlocs.']);
        end
        % EEGLAB Cartesian X points anteriorly and Y points toward the left.
        % Rotate into conventional display coordinates: anterior up.
        map_x = -cartesian_y;
        map_y = cartesian_x;
        coordinate_source = 'EEGLAB Cartesian X/Y';
    end

    excluded_labels = {'lhe', 'rhe', 'le', 'a2'};
    normalized_labels = lower(strtrim(string(all_labels)));
    excluded = ismember(normalized_labels, excluded_labels);
    finite_coordinates = isfinite(map_x) & isfinite(map_y);
    scalp_channels = ~excluded & finite_coordinates;
    scalp_indices = find(scalp_channels);

    % This experiment was recorded with exactly 26 scalp electrodes plus
    % four non-scalp eye/reference channels (lhe, rhe, LE, and A2). Check
    % the complete label set explicitly so an incomplete or wrong montage
    % cannot silently produce a publication figure.
    expected_scalp_labels = lower(string({ ...
        'MiPf', 'LLPf', 'RLPf', 'LMPf', 'RMPf', 'LDFr', 'RDFr', ...
        'LMFr', 'RMFr', 'LLFr', 'RLFr', 'LMCe', 'RMCe', 'LDCe', ...
        'RDCe', 'MiCe', 'MiPa', 'LLTe', 'RLTe', 'LDPa', 'RDPa', ...
        'LLOc', 'RLOc', 'LMOc', 'RMOc', 'MiOc'}));
    actual_scalp_labels = normalized_labels(scalp_indices);
    missing_scalp_labels = setdiff(expected_scalp_labels, actual_scalp_labels);
    unexpected_scalp_labels = setdiff(actual_scalp_labels, expected_scalp_labels);
    if numel(scalp_indices) ~= 26 || ~isempty(missing_scalp_labels) || ...
            ~isempty(unexpected_scalp_labels)
        error(['Expected exactly the verified 26-electrode scalp montage after ' ...
            'excluding lhe, rhe, LE, and A2. Found %d channels. Missing: %s. ' ...
            'Unexpected: %s.'], numel(scalp_indices), ...
            strjoin(missing_scalp_labels, ', '), ...
            strjoin(unexpected_scalp_labels, ', '));
    end

    head_radius = max(hypot(map_x(scalp_channels), map_y(scalp_channels)));
    if ~isfinite(head_radius) || head_radius <= 0
        error('Could not determine a valid head radius from ERP.chanlocs.');
    end
    head_radius = head_radius * 1.04;

    hold(ax, 'on');
    outline_color = [0.20 0.20 0.20];
    outline_width = 1.25;
    angle = linspace(0, 2*pi, 361);
    plot(ax, head_radius*cos(angle), head_radius*sin(angle), ...
        'Color', outline_color, 'LineWidth', outline_width);

    % Nose and ears provide orientation without dominating the map.
    plot(ax, head_radius*[-0.09 0 0.09], ...
        head_radius*[0.995 1.14 0.995], ...
        'Color', outline_color, 'LineWidth', outline_width);
    ear_angle = linspace(-pi/2, pi/2, 60);
    plot(ax, -head_radius - 0.075*head_radius*cos(ear_angle), ...
        0.22*head_radius*sin(ear_angle), ...
        'Color', outline_color, 'LineWidth', outline_width);
    plot(ax, head_radius + 0.075*head_radius*cos(ear_angle), ...
        0.22*head_radius*sin(ear_angle), ...
        'Color', outline_color, 'LineWidth', outline_width);

    scatter(ax, map_x(scalp_channels), map_y(scalp_channels), 24, ...
        [0.76 0.76 0.76], 'filled', 'MarkerEdgeColor', [0.52 0.52 0.52], ...
        'LineWidth', 0.55);

    highlight_color = [0.80 0.12 0.12];
    scatter(ax, map_x(selected_indices), map_y(selected_indices), 105, ...
        highlight_color, 'filled', 'MarkerEdgeColor', 'white', 'LineWidth', 1.1);

    label_offset = 0.120 * head_radius;
    for k = 1:numel(selected_indices)
        index = selected_indices(k);
        if map_x(index) < 0
            label_x = map_x(index) - label_offset;
            label_alignment = 'right';
        else
            label_x = map_x(index) + label_offset;
            label_alignment = 'left';
        end
        text(ax, label_x, map_y(index), selected_labels{k}, ...
            'FontName', 'Arial', 'FontSize', 9, 'FontWeight', 'bold', ...
            'Color', [0.12 0.12 0.12], 'HorizontalAlignment', label_alignment, ...
            'VerticalAlignment', 'middle');
    end

    title(ax, 'Scalp locations (n = 26)', 'FontName', 'Arial', ...
        'FontSize', 10.5, 'FontWeight', 'bold');
    fprintf(['Channel map coordinates: %s. Plotted %d verified scalp electrodes; ' ...
        'excluded lhe, rhe, LE, and A2.\n'], coordinate_source, numel(scalp_indices));
    axis(ax, 'equal');
    xlim(ax, 1.25*head_radius*[-1 1]);
    ylim(ax, 1.25*head_radius*[-1 1]);
    axis(ax, 'off');
    hold(ax, 'off');
end

function value = chanloc_value(chanloc, field_name)
    value = NaN;
    if ~isfield(chanloc, field_name), return; end
    raw = chanloc.(field_name);
    if isnumeric(raw) && isscalar(raw)
        value = double(raw);
    elseif (ischar(raw) || isstring(raw)) && isscalar(string(raw))
        parsed = str2double(string(raw));
        if isfinite(parsed), value = double(parsed); end
    end
end

function text = describe_bins(bins)
    bins = sort(unique(double(bins(:)')));
    if numel(bins) == 1
        text = sprintf('%d (n=1)', bins);
    elseif all(diff(bins) == 1)
        text = sprintf('%d-%d (n=%d)', bins(1), bins(end), numel(bins));
    else
        text = sprintf('%d..%d (n=%d, noncontiguous)', ...
            bins(1), bins(end), numel(bins));
    end
end

function print_metadata_diagnostics(ERP, metadata_files)
    fprintf(2, '\nCould not infer all four condition groups.\n');
    descriptions = get_bin_descriptions(ERP);
    fprintf(2, 'First ERP.bindescr entries:\n');
    if isempty(descriptions)
        fprintf(2, '  <ERP.bindescr is empty or absent>\n');
    else
        for k = 1:min(10, numel(descriptions))
            fprintf(2, '  bin %d: %s\n', k, descriptions(k));
        end
    end

    fprintf(2, 'Nearby candidate metadata files:\n');
    if isempty(metadata_files)
        fprintf(2, '  <none found>\n');
    else
        for k = 1:min(20, numel(metadata_files))
            fprintf(2, '  %s\n', metadata_files(k));
        end
        if numel(metadata_files) > 20
            fprintf(2, '  ... and %d more\n', numel(metadata_files) - 20);
        end
    end
    fprintf(2, ['Provide verified stimulus IDs in good_ids and bad_ids near the top ' ...
        'of the script. Under the manual fallback, distracted bins equal IDs + 720.\n']);
end
