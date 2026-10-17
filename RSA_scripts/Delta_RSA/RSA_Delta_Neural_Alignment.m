%% Delta RSA Analysis and RSA Summary Metrics
% Generates the Delta RSA figures and reports Peak RSA and significant
% cluster coverage.
%
% Delta RSA (Eq. 4):
%   Δρ_m(s,c,l,t) = ρ_{m,Places365}(s,c,l,t) - ρ_{m,ImageNet}(s,c,l,t)
%   Positive = stronger EEG-CNN alignment for Places365-pretrained model
%   Negative = stronger alignment for ImageNet-pretrained model
%
% RSA summary metrics:
%   Peak RSA (ρ*_m)                - max grand-avg RSA, post-stim window
%   Cluster Coverage (φ_m)         - proportion of post-stimulus
%                                      (layer×condition×timepoint) entries in a sig cluster
%
% Prerequisites:
%   - All 6 RSA cache files must exist (RSA_timecourse_data_cache_*.mat)
%   - Cluster permutation results must exist in RSA_Outputs/
%   - Statistics and Machine Learning Toolbox (for tcdf)
%   - Parallel Computing Toolbox (optional, speeds up permutations)

clear; clc; close all;

%% ============================================================================
%  CONFIGURATION
%% ============================================================================

SCRIPT_DIR      = fileparts(mfilename('fullpath'));
REPO_DIR        = fileparts(fileparts(SCRIPT_DIR));
RSA_OUTPUTS_DIR = fullfile(REPO_DIR, 'RSA_Outputs');
CACHE_DIR       = fullfile(RSA_OUTPUTS_DIR, 'cache');
FIGURES_DIR     = fullfile(RSA_OUTPUTS_DIR, 'DeltaRSA');
DELTA_CLUSTER_DIR = fullfile(REPO_DIR, 'RSA_Difference_Significant');

if ~exist(FIGURES_DIR, 'dir')
    mkdir(FIGURES_DIR);
end

ARCHITECTURES    = {'AlexNet', 'ResNet18', 'ResNet50'};
DATASETS         = {'Places365', 'ImageNet'};
CONDITIONS       = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
CONDITION_LABELS = {'Good-attended', 'Bad-attended', ...
    'Good-distracted', 'Bad-distracted'};

% Time axis: -100 to 596 ms at 4 ms resolution (175 timepoints)
TIME_AXIS        = -100:4:596;
NUM_TIMEPOINTS   = length(TIME_AXIS);   % 175
NUM_PARTICIPANTS = 34;
POST_STIM_MASK   = TIME_AXIS >= 0;      % Peak RSA and cluster-coverage window

% Permutation test parameters (matching individual model scripts)
NUM_PERMUTATIONS    = 10000;
CLUSTER_ALPHA       = 0.05;   % Uncorrected threshold for cluster forming
CLUSTER_P_THRESHOLD = 0.05;   % Cluster-level significance
MIN_CLUSTER_SIZE    = 2;      % Minimum timepoints per cluster
USE_STANDARDIZED_DELTA_RESULTS = true; % Reuse the Table 3 permutation outputs

fprintf('=================================================================\n');
fprintf('DELTA RSA ANALYSIS AND RSA SUMMARY METRICS\n');
fprintf('=================================================================\n');
fprintf('Output directory: %s\n', FIGURES_DIR);
fprintf('Architectures   : %s\n', strjoin(ARCHITECTURES, ', '));
fprintf('Permutations    : %d\n', NUM_PERMUTATIONS);
fprintf('=================================================================\n\n');

%% ============================================================================
%  FILE PATH MAPPING
%% ============================================================================

% Cache files (in RSA_Outputs/cache)
CACHE_FILES.AlexNet.Places365  = 'RSA_timecourse_data_cache_alexnet_places365_rdm.mat';
CACHE_FILES.AlexNet.ImageNet   = 'RSA_timecourse_data_cache_alexnet_imagenet_rdm.mat';
CACHE_FILES.ResNet18.Places365 = 'RSA_timecourse_data_cache_resnet18_places365_rdm.mat';
CACHE_FILES.ResNet18.ImageNet  = 'RSA_timecourse_data_cache_resnet18_imagenet_rdm.mat';
CACHE_FILES.ResNet50.Places365 = 'RSA_timecourse_data_cache_resnet50_places365_rdm.mat';
CACHE_FILES.ResNet50.ImageNet  = 'RSA_timecourse_data_cache_resnet50_imagenet_rdm.mat';

% Use one Spearman-rho color range for every architecture and pretraining
% dataset. Limits are derived from all six grand-average caches and rounded
% outward to 0.001 so cross-model color comparisons remain meaningful.
COMMON_RSA_CLIM = compute_common_rsa_clim( ...
    CACHE_DIR, CACHE_FILES, ARCHITECTURES, DATASETS);
fprintf('Common RSA color limits: [%.3f, %.3f]\n', ...
    COMMON_RSA_CLIM(1), COMMON_RSA_CLIM(2));

%% ============================================================================
%  MAIN ANALYSIS LOOP  (one pass per architecture)
%% ============================================================================

% Pre-allocate RSA summary metric storage (6 model-dataset combinations)
model_keys  = {};
peak_rsa_v  = [];
phi_v       = [];
delta_figure_pngs = cell(1, numel(ARCHITECTURES));

for arch_idx = 1:length(ARCHITECTURES)
    arch = ARCHITECTURES{arch_idx};

    fprintf('\n%s\n', repmat('=', 1, 60));
    fprintf('ARCHITECTURE: %s\n', arch);
    fprintf('%s\n\n', repmat('=', 1, 60));

    % ------------------------------------------------------------------
    % 1. Load RSA cache data for Places365 and ImageNet
    % ------------------------------------------------------------------
    rsa_arrays = struct();    % rsa_arrays.(ds): [34 × n_layers × 4 × 175]
    n_layers = 0;

    for ds_idx = 1:length(DATASETS)
        ds        = DATASETS{ds_idx};
        cache_f   = fullfile(CACHE_DIR, CACHE_FILES.(arch).(ds));

        if ~exist(cache_f, 'file')
            error(['Cache file not found: %s\n' ...
                   'Please run the corresponding ClusterPermutation script first.'], cache_f);
        end

        fprintf('Loading %s-%s ...\n', arch, ds);
        tmp = load(cache_f, 'timecourse_RSA');
        rsa_arrays.(ds) = tmp.timecourse_RSA;   % [34 × layers × 4 × 175]

        % AlexNet RSA uses its five convolutional layers only. Older caches
        % may also contain two classifier layers, which must not enter Delta RSA.
        if strcmp(arch, 'AlexNet')
            if size(rsa_arrays.(ds), 2) < 5
                error('AlexNet-%s contains only %d layers; five CNN layers are required.', ...
                    ds, size(rsa_arrays.(ds), 2));
            end
            rsa_arrays.(ds) = rsa_arrays.(ds)(:, 1:5, :, :);
        end

        [~, n_l, ~, n_t] = size(rsa_arrays.(ds));
        if ds_idx == 1
            n_layers = n_l;
        elseif n_l ~= n_layers
            error('%s layer mismatch: Places365 has %d layers, ImageNet has %d.', ...
                arch, n_layers, n_l);
        end
        fprintf('  Shape: [%d × %d layers × 4 conditions × %d timepoints]\n', ...
            NUM_PARTICIPANTS, n_l, n_t);
    end

    % ------------------------------------------------------------------
    % 2. Load cluster permutation results for both datasets
    % ------------------------------------------------------------------
    cp_results = struct();    % cp_results.(ds).(cond) = cluster_results substruct

    for ds_idx = 1:length(DATASETS)
        ds      = DATASETS{ds_idx};
        cp_file = fullfile(RSA_OUTPUTS_DIR, ...
                    sprintf('%s-%s', arch, ds), ...
                    sprintf('%s-Timecourse-ClusterPermutation-TimeOnly', arch), ...
                    'cluster_permutation_results.mat');

        if exist(cp_file, 'file')
            loaded = load(cp_file, 'cluster_results');
            cp_results.(ds) = loaded.cluster_results;
            fprintf('Loaded cluster results for %s-%s\n', arch, ds);
        else
            warning('Cluster results not found: %s', cp_file);
            cp_results.(ds) = [];
        end
    end

    % ------------------------------------------------------------------
    % 3. Compute grand-average RSA heatmaps and per-participant delta
    % ------------------------------------------------------------------
    grand_avg   = struct();   % grand_avg.(ds).(cond): [n_layers × 175]
    delta_3d    = struct();   % delta_3d.(cond): [34 × n_layers × 175]

    for cond_idx = 1:length(CONDITIONS)
        cond = CONDITIONS{cond_idx};

        for ds_idx = 1:length(DATASETS)
            ds = DATASETS{ds_idx};
            % Mean across participants (dim 1), squeeze condition dim
            ga = squeeze(mean(rsa_arrays.(ds)(:, :, cond_idx, :), 1, 'omitnan'));
            grand_avg.(ds).(cond) = ga;           % [n_layers × 175]
        end

        % Per-participant delta (Places365 minus ImageNet)
        d3d = squeeze(rsa_arrays.Places365(:, :, cond_idx, :)) - ...
              squeeze(rsa_arrays.ImageNet(:,   :, cond_idx, :));
        delta_3d.(cond) = d3d;                    % [34 × n_layers × 175]
    end

    % ------------------------------------------------------------------
    % 4. Cluster permutation test on Δρ (one-sided: P365 > ImageNet)
    % ------------------------------------------------------------------
    standardized_file = fullfile(DELTA_CLUSTER_DIR, arch, ...
        sprintf('%s_DeltaRSA_ClusterPermutation_Results.mat', arch));
    if USE_STANDARDIZED_DELTA_RESULTS && exist(standardized_file, 'file')
        fprintf('\nLoading standardized Delta RSA clusters for %s...\n', arch);
        delta_cp = load_standardized_delta_results(standardized_file, ...
            delta_3d, CONDITIONS, TIME_AXIS, n_layers);
    else
        fprintf('\nRunning cluster permutation test on Δρ (%s)...\n', arch);
        delta_cp = struct();   % delta_cp.(cond) = results struct

        for cond_idx = 1:length(CONDITIONS)
            cond = CONDITIONS{cond_idx};
            fprintf('  Condition %d/4: %s\n', cond_idx, CONDITION_LABELS{cond_idx});

            delta_cp.(cond) = run_cluster_perm_1d( ...
                delta_3d.(cond), NUM_PERMUTATIONS, CLUSTER_ALPHA, ...
                CLUSTER_P_THRESHOLD, MIN_CLUSTER_SIZE, n_layers, NUM_TIMEPOINTS);

            fprintf('    → %d significant clusters\n', delta_cp.(cond).num_significant);
        end
    end

    % ------------------------------------------------------------------
    % 5. Generate combined figure (Figs 5 / 6 / 7 style)
    % ------------------------------------------------------------------
    fig_base = fullfile(FIGURES_DIR, sprintf('%s_DeltaRSA_AllConditions', arch));
    generate_combined_figure(arch, grand_avg, delta_3d, cp_results, delta_cp, ...
        TIME_AXIS, n_layers, CONDITIONS, CONDITION_LABELS, ...
        COMMON_RSA_CLIM, fig_base);
    delta_figure_pngs{arch_idx} = [fig_base '.png'];
    fprintf('Saved figures:\n  %s.pdf\n  %s.png\n', fig_base, fig_base);

    % ------------------------------------------------------------------
    % 6. Compute Peak RSA and cluster coverage for both datasets
    % ------------------------------------------------------------------
    for ds_idx = 1:length(DATASETS)
        ds       = DATASETS{ds_idx};
        key      = sprintf('%s_%s', arch, ds);
        model_keys{end+1} = key;  %#ok<SAGROW>

        % ρ*_m (Eq. 5): max grand-avg RSA over post-stim (layer, t), mean over conditions
        peak_per_cond = zeros(1, length(CONDITIONS));
        for cond_idx = 1:length(CONDITIONS)
            cond  = CONDITIONS{cond_idx};
            ga    = grand_avg.(ds).(cond);          % [n_layers × 175]
            ga_ps = ga(:, POST_STIM_MASK);          % restrict to post-stim
            peak_per_cond(cond_idx) = max(ga_ps(:));
        end
        peak_rsa_v(end+1) = mean(peak_per_cond);   %#ok<SAGROW>

        % φ_m — significant cluster extent coverage:
        %   proportion of post-stimulus condition × layer × timepoint
        %   entries belonging to at least one significant temporal cluster.
        %   φ_m = 1/(|C|·|L_m|·|T|) Σ_c Σ_l Σ_t
        %         1[t belongs to a significant cluster at layer l, condition c].
        % A logical mask is used so overlapping clusters cannot be double-counted.
        significant_extent_mask = false(length(CONDITIONS), n_layers, NUM_TIMEPOINTS);

        if ~isempty(cp_results.(ds))
            cr = cp_results.(ds);
            for cond_idx = 1:length(CONDITIONS)
                cond = CONDITIONS{cond_idx};
                if isfield(cr, cond) && ~isempty(cr.(cond).observed_clusters)
                    clusters = cr.(cond).observed_clusters;
                    sig_mask = logical(cr.(cond).significant_mask(:)');
                    valid_layer = arrayfun(@(x) x.layer <= n_layers, clusters);
                    sig_clusters = clusters(sig_mask & valid_layer);

                    for cluster_idx = 1:length(sig_clusters)
                        cluster = sig_clusters(cluster_idx);
                        if isfield(cluster, 'time_range')
                            time_idx = cluster.time_range(1):cluster.time_range(end);
                        elseif isfield(cluster, 'start_timepoint') && ...
                                isfield(cluster, 'end_timepoint')
                            time_idx = cluster.start_timepoint:cluster.end_timepoint;
                        else
                            error(['Cluster result for %s-%s lacks time_range or ' ...
                                'start/end_timepoint fields.'], arch, ds);
                        end

                        time_idx = time_idx(time_idx >= 1 & time_idx <= NUM_TIMEPOINTS);
                        significant_extent_mask(cond_idx, cluster.layer, time_idx) = true;
                    end
                end
            end
        end
        % Restrict both numerator and denominator to 0--596 ms. Clusters may
        % be estimated over the full epoch, but pre-stimulus samples do not
        % contribute to the model-level coverage metric.
        post_stim_extent_mask = significant_extent_mask(:, :, POST_STIM_MASK);
        n_post_stim_timepoints = nnz(POST_STIM_MASK);
        phi_v(end+1) = nnz(post_stim_extent_mask) / ...
            (length(CONDITIONS) * n_layers * n_post_stim_timepoints);  %#ok<SAGROW>

        fprintf('  RSA summary  %s-%s: ρ* = %.5f,  φ_cov = %.4f\n', ...
            arch, ds, peak_rsa_v(end), phi_v(end));
    end
end

% Remove one common outer border while retaining identical panel geometry
% across the three architecture figures.
trim_common_white_border(delta_figure_pngs, 6);

%% ============================================================================
%  RSA SUMMARY TABLE
%% ============================================================================

fprintf('\n%s\n', repmat('=', 1, 60));
fprintf('PEAK RSA AND SIGNIFICANT-CLUSTER COVERAGE\n');
fprintf('%s\n\n', repmat('=', 1, 60));

% Preserve the declared architecture order and list Places365 before
% ImageNet within each architecture. No composite score or ranking is used.
display_order = 1:numel(model_keys);

fprintf('%-25s  %-12s  %-12s  %-12s\n', ...
    'Model', 'Pretrained', 'Peak RSA', 'Clust Cover');
fprintf('%s\n', repmat('-', 1, 63));

for i = 1:numel(display_order)
    k = display_order(i);
    parts = strsplit(model_keys{k}, '_');
    fprintf('%-25s  %-12s  %-12.5f  %-12.4f\n', ...
        parts{1}, parts{2}, peak_rsa_v(k), phi_v(k));
end

T = table(model_keys(:), peak_rsa_v(:), phi_v(:), ...
    'VariableNames', {'Model', 'PeakRSA', 'ClusterCoverage'});
summary_csv = fullfile(FIGURES_DIR, 'rsa_summary_metrics.csv');
writetable(T, summary_csv);

rsa_summary.model_keys       = model_keys;
rsa_summary.peak_rsa         = peak_rsa_v;
rsa_summary.cluster_coverage = phi_v;
save(fullfile(FIGURES_DIR, 'rsa_summary_metrics.mat'), 'rsa_summary');

fprintf('\nRSA summary table saved: %s\n', summary_csv);
fprintf('Delta RSA analysis complete!\n');

%% ============================================================================
%  HELPER FUNCTIONS
%% ============================================================================

function common_clim = compute_common_rsa_clim(cache_dir, cache_files, ...
        architectures, datasets)
    global_min = inf;
    global_max = -inf;

    for arch_idx = 1:numel(architectures)
        arch = architectures{arch_idx};
        for ds_idx = 1:numel(datasets)
            ds = datasets{ds_idx};
            cache_file = fullfile(cache_dir, cache_files.(arch).(ds));
            assert(exist(cache_file, 'file') == 2, ...
                'RSA cache not found: %s', cache_file);
            S = load(cache_file, 'timecourse_RSA');
            rsa = S.timecourse_RSA;
            if strcmp(arch, 'AlexNet')
                rsa = rsa(:, 1:min(5, size(rsa, 2)), :, :);
            end
            grand_average = squeeze(mean(rsa, 1, 'omitnan'));
            global_min = min(global_min, min(grand_average, [], 'all'));
            global_max = max(global_max, max(grand_average, [], 'all'));
        end
    end

    rounding_step = 0.001;
    common_clim = [floor(global_min / rounding_step), ...
        ceil(global_max / rounding_step)] * rounding_step;
end

% --------------------------------------------------------------------------

function delta_cp = load_standardized_delta_results(result_file, delta_3d, ...
        conditions, time_axis, n_layers)
    % Reuse the canonical one-sided participant-wise Delta RSA permutation
    % output used by Generate_Delta_RSA_ROI_Table.m. This keeps the figure
    % cluster overlays identical to the values reported in Table 3.
    S = load(result_file, 'cluster_results', 'delta_RSA', 'selected_times', ...
        'num_layers', 'CLUSTER_P_THRESHOLD');

    if S.num_layers ~= n_layers
        error('%s reports %d layers, but the current cache has %d.', ...
            result_file, S.num_layers, n_layers);
    end
    if ~isequal(S.selected_times(:)', time_axis(:)')
        error('Time axis mismatch between the cache and %s.', result_file);
    end

    delta_cp = struct();
    for cond_idx = 1:numel(conditions)
        cond = conditions{cond_idx};
        canonical_delta = squeeze(S.delta_RSA(:, :, cond_idx, :));
        if ~isequaln(canonical_delta, delta_3d.(cond))
            error(['Delta RSA cache does not match %s for condition %s. ' ...
                'Re-run Delta_RSA_ClusterPermutation.m first.'], result_file, cond);
        end

        results = S.cluster_results.(cond);
        clusters = results.observed_clusters;
        for cluster_idx = 1:numel(clusters)
            clusters(cluster_idx).time_range = [ ...
                clusters(cluster_idx).start_timepoint, ...
                clusters(cluster_idx).end_timepoint];
        end

        significant_mask = false(1, numel(clusters));
        if isfield(results, 'significant_indices') && ...
                ~isempty(results.significant_indices)
            significant_mask(results.significant_indices) = true;
        elseif ~isempty(clusters)
            significant_mask = [clusters.pval] < S.CLUSTER_P_THRESHOLD;
        end

        results.observed_clusters = clusters;
        results.significant_mask = significant_mask;
        results.num_significant = sum(significant_mask);
        delta_cp.(cond) = results;
        fprintf('  %-17s: %d significant clusters\n', ...
            cond, results.num_significant);
    end
end

% --------------------------------------------------------------------------

function results = run_cluster_perm_1d(data, n_perms, cl_alpha, cl_p_thresh, min_sz, n_layers, n_tp)
    % One-sided (positive) cluster-based permutation test with sign-flip.
    % data : [n_participants × n_layers × n_timepoints]
    % Tests H1: mean(Δρ) > 0  (i.e. Places365 alignment > ImageNet alignment)

    n_participants = size(data, 1);
    df             = n_participants - 1;

    % --- Observed t-statistics ---
    m  = squeeze(mean(data, 1, 'omitnan'));              % [n_layers × n_tp]
    s  = squeeze(std(data,  0, 1, 'omitnan'));
    nv = squeeze(sum(~isnan(data), 1));
    t_obs = m ./ (s ./ sqrt(nv));
    t_obs(~isfinite(t_obs)) = 0;

    % One-sided p-values (right tail)
    p_obs           = 1 - tcdf(t_obs, df);
    supra_mask      = (p_obs < cl_alpha) & (t_obs > 0);

    % --- Observed clusters (1D time-only per layer) ---
    obs_clusters    = find_clusters_1d(supra_mask, n_layers, n_tp);
    obs_clusters    = annotate_clusters(obs_clusters, t_obs);
    obs_clusters    = filter_by_size(obs_clusters, min_sz);

    % --- Null distribution via sign-flip ---
    null_max = zeros(n_perms, 1);

    parfor perm = 1:n_perms
        signs    = (rand(n_participants, 1) > 0.5) * 2 - 1;
        sh_data  = data .* signs;

        m_sh  = squeeze(mean(sh_data, 1, 'omitnan'));
        s_sh  = squeeze(std(sh_data,  0, 1, 'omitnan'));
        nv_sh = squeeze(sum(~isnan(sh_data), 1));
        t_sh  = m_sh ./ (s_sh ./ sqrt(nv_sh));
        t_sh(~isfinite(t_sh)) = 0;

        p_sh   = 1 - tcdf(t_sh, df);
        mask_sh = (p_sh < cl_alpha) & (t_sh > 0);

        cl_sh = find_clusters_1d(mask_sh, n_layers, n_tp);
        cl_sh = annotate_clusters(cl_sh, t_sh);
        cl_sh = filter_by_size(cl_sh, min_sz);

        if ~isempty(cl_sh)
            null_max(perm) = max([cl_sh.mass]);
        end
    end

    % --- Cluster p-values ---
    for ci = 1:length(obs_clusters)
        obs_clusters(ci).pval = ...
            (sum(null_max >= obs_clusters(ci).mass) + 1) / (n_perms + 1);
    end

    % --- Significant clusters ---
    if ~isempty(obs_clusters)
        sig_mask = [obs_clusters.pval] < cl_p_thresh;
    else
        sig_mask = logical([]);
    end

    results.observed_tvals    = t_obs;
    results.observed_clusters = obs_clusters;
    results.significant_mask  = sig_mask;
    results.null_distribution = null_max;
    results.num_significant   = sum(sig_mask);
end

% --------------------------------------------------------------------------

function clusters = find_clusters_1d(binary_mask, n_layers, n_tp)
    % Find 1-D temporal runs within each layer (same logic as individual scripts).
    clusters  = [];
    clust_id  = 0;

    for layer = 1:n_layers
        row     = binary_mask(layer, :);
        padded  = [0, row, 0];
        trans   = diff(padded);
        starts  = find(trans ==  1);
        ends    = find(trans == -1) - 1;

        for r = 1:length(starts)
            clust_id = clust_id + 1;
            t_idx    = starts(r):ends(r);
            pixels   = sub2ind([n_layers, n_tp], repmat(layer, 1, length(t_idx)), t_idx);

            clusters(clust_id).pixels     = pixels(:);   %#ok<AGROW>
            clusters(clust_id).id         = clust_id;    %#ok<AGROW>
            clusters(clust_id).layer      = layer;       %#ok<AGROW>
            clusters(clust_id).time_range = [starts(r), ends(r)]; %#ok<AGROW>
        end
    end
end

% --------------------------------------------------------------------------

function clusters = annotate_clusters(clusters, t_vals)
    % Add `.size` and `.mass` (sum of positive t-values) to each cluster.
    for ci = 1:length(clusters)
        tv   = t_vals(clusters(ci).pixels);
        clusters(ci).size = length(tv);
        clusters(ci).mass = sum(tv(tv > 0));
    end
end

% --------------------------------------------------------------------------

function clusters = filter_by_size(clusters, min_sz)
    if isempty(clusters)
        return;
    end
    clusters = clusters([clusters.size] >= min_sz);
end

% --------------------------------------------------------------------------

function generate_combined_figure(arch, grand_avg, delta_3d, cp_results, delta_cp, ...
        time_axis, n_layers, conditions, cond_labels, common_rsa_clim, save_base)
    % Paper-style figure: 4 rows (conditions) × 3 columns (P365 | ImageNet | Δρ)
    % Black horizontal segments = significant temporal clusters (within-layer).

    n_conds = length(conditions);

    % --- Global colour limits per column (shared across conditions) ---
    ga_delta_all = [];
    for ci = 1:n_conds
        cond = conditions{ci};
        tmp_delta    = squeeze(mean(delta_3d.(cond), 1, 'omitnan'));
        ga_delta_all = [ga_delta_all; tmp_delta(:)];                    %#ok<AGROW>
    end

    clim_p365  = common_rsa_clim;
    clim_inet  = common_rsa_clim;
    max_d      = max(abs(ga_delta_all));
    clim_delta = [-max_d, max_d];

    % --- Build figure ---
    % Reproduce the earlier, more open manuscript layout. Explicit panel
    % positions keep each heatmap compact and reserve real whitespace
    % between the three axes/colorbar groups.
    fig = figure('Position', [50, 50, 1750, 1010], 'Color', 'white', ...
        'PaperPositionMode', 'auto');
    font_ticks = 11;
    font_labels = 12;
    font_titles = 13;
    font_colorbar = 11;
    column_x = [0.040, 0.355, 0.670];
    row_y = [0.750, 0.530, 0.310, 0.090];
    panel_width = 0.205;
    panel_height = 0.125;
    colorbar_gap = 0.007;
    colorbar_width = 0.015;

    for ci = 1:n_conds
        cond     = conditions{ci};
        ga_p365  = grand_avg.Places365.(cond);          % [n_layers × 175]
        ga_inet  = grand_avg.ImageNet.(cond);
        ga_delta = squeeze(mean(delta_3d.(cond), 1, 'omitnan'));

        % ---- Column 1: Places365 ----------------------------------------
        panel_pos = [column_x(1), row_y(ci), panel_width, panel_height];
        ax = axes(fig, 'Position', panel_pos);
        imagesc(ax, time_axis, 1:n_layers, ga_p365);
        caxis(ax, clim_p365);
        colormap(ax, jet);
        cb = colorbar(ax); cb.Label.String = 'Spearman''s \rho';
        ax.Position = panel_pos;
        cb.Position = [panel_pos(1) + panel_pos(3) + colorbar_gap, ...
            panel_pos(2), colorbar_width, panel_pos(4)];
        style_colorbar(cb, font_colorbar, font_labels);
        format_rsa_colorbar(cb, common_rsa_clim);
        hold(ax, 'on');
        xline(ax, 0, 'k--', 'LineWidth', 1.5);
        if ~isempty(cp_results.Places365) && isfield(cp_results.Places365, cond)
            overlay_clusters(cp_results.Places365.(cond), time_axis, n_layers);
        end
        xlabel(ax, 'Time (ms)', 'FontSize', font_labels, 'FontWeight', 'bold');
        ylabel(ax, 'Layer', 'FontSize', font_labels, 'FontWeight', 'bold');
        format_layer_axis(ax, n_layers, font_ticks);
        format_time_axis(ax, time_axis);
        title(sprintf('%s – Places365', cond_labels{ci}), ...
            'FontSize', font_titles, 'FontWeight', 'bold');

        % ---- Column 2: ImageNet -----------------------------------------
        panel_pos = [column_x(2), row_y(ci), panel_width, panel_height];
        ax = axes(fig, 'Position', panel_pos);
        imagesc(ax, time_axis, 1:n_layers, ga_inet);
        caxis(ax, clim_inet);
        colormap(ax, jet);
        cb = colorbar(ax); cb.Label.String = 'Spearman''s \rho';
        ax.Position = panel_pos;
        cb.Position = [panel_pos(1) + panel_pos(3) + colorbar_gap, ...
            panel_pos(2), colorbar_width, panel_pos(4)];
        style_colorbar(cb, font_colorbar, font_labels);
        format_rsa_colorbar(cb, common_rsa_clim);
        % Avoid repeating the long colorbar descriptor between columns.
        hold(ax, 'on');
        xline(ax, 0, 'k--', 'LineWidth', 1.5);
        if ~isempty(cp_results.ImageNet) && isfield(cp_results.ImageNet, cond)
            overlay_clusters(cp_results.ImageNet.(cond), time_axis, n_layers);
        end
        xlabel(ax, 'Time (ms)', 'FontSize', font_labels, 'FontWeight', 'bold');
        ylabel(ax, 'Layer', 'FontSize', font_labels, 'FontWeight', 'bold');
        format_layer_axis(ax, n_layers, font_ticks);
        format_time_axis(ax, time_axis);
        title(sprintf('%s – ImageNet', cond_labels{ci}), ...
            'FontSize', font_titles, 'FontWeight', 'bold');

        % ---- Column 3: Δρ -----------------------------------------------
        panel_pos = [column_x(3), row_y(ci), panel_width, panel_height];
        ax = axes(fig, 'Position', panel_pos);
        imagesc(ax, time_axis, 1:n_layers, ga_delta);
        caxis(ax, clim_delta);
        colormap(ax, redblue_cmap(256));
        % Keep only the compact Delta-rho colorbar label; the panel title
        % identifies the pretraining contrast.
        cb = colorbar(ax); cb.Label.String = '\Delta\rho';
        ax.Position = panel_pos;
        cb.Position = [panel_pos(1) + panel_pos(3) + colorbar_gap, ...
            panel_pos(2), colorbar_width, panel_pos(4)];
        style_colorbar(cb, font_colorbar, font_labels);
        hold(ax, 'on');
        xline(ax, 0, 'k--', 'LineWidth', 1.5);
        if isfield(delta_cp, cond) && ~isempty(delta_cp.(cond).significant_mask) && ...
                any(delta_cp.(cond).significant_mask)
            dc       = delta_cp.(cond);
            sig_cl   = dc.observed_clusters(dc.significant_mask);
            for k = 1:length(sig_cl)
                t1 = time_axis(sig_cl(k).time_range(1));
                t2 = time_axis(sig_cl(k).time_range(2));
                ly = sig_cl(k).layer;
                plot([t1 t2], [ly ly], 'k-', 'LineWidth', 3);
            end
        end
        xlabel(ax, 'Time (ms)', 'FontSize', font_labels, 'FontWeight', 'bold');
        ylabel(ax, 'Layer', 'FontSize', font_labels, 'FontWeight', 'bold');
        format_layer_axis(ax, n_layers, font_ticks);
        format_time_axis(ax, time_axis);
        title(ax, sprintf('%s – \\Delta\\rho (P365 – ImgNet)', cond_labels{ci}), ...
            'FontSize', font_titles, 'FontWeight', 'bold', ...
            'Interpreter', 'tex');
    end

    sgtitle(fig, sprintf('%s: RSA Heatmaps Across Layers and Time', arch), ...
        'FontSize', 16, 'FontWeight', 'bold');
    exportgraphics(fig, [save_base '.pdf'], ...
        'ContentType', 'vector', 'BackgroundColor', 'white');
    % Fixed raster canvas prevents model-dependent widths. A common crop is
    % applied after all three architectures have been rendered.
    output_dpi = 300;
    target_width_px = 4400;
    target_height_px = 2540;
    set(fig, 'PaperUnits', 'inches', ...
        'PaperPosition', [0, 0, target_width_px / output_dpi, ...
            target_height_px / output_dpi], ...
        'PaperSize', [target_width_px / output_dpi, ...
            target_height_px / output_dpi], ...
        'InvertHardcopy', 'off');
    output_png = [save_base '.png'];
    temp_png = [tempname(fileparts(save_base)) '.png'];
    print(fig, temp_png, '-dpng', sprintf('-r%d', output_dpi));
    close(fig);
    [move_ok, move_message] = movefile(temp_png, output_png, 'f');
    assert(move_ok, 'Could not replace %s: %s', output_png, move_message);
end

% --------------------------------------------------------------------------

function trim_common_white_border(files, margin_px)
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
                'Delta RSA figures must have identical dimensions before trimming.');
        end
        visible = any(image_data(:, :, 1:min(3, size(image_data, 3))) < 250, 3);
        rows = find(any(visible, 2));
        cols = find(any(visible, 1));
        assert(~isempty(rows) && ~isempty(cols), ...
            'No visible content found in %s.', files{file_idx});
        top = min(top, rows(1));
        bottom = max(bottom, rows(end));
        left = min(left, cols(1));
        right = max(right, cols(end));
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

    fprintf('Trimmed Delta RSA figures to common size: %d x %d px.\n', ...
        right - left + 1, bottom - top + 1);
end

% --------------------------------------------------------------------------

function format_time_axis(ax, time_axis)
    xlim(ax, [time_axis(1), time_axis(end)]);
    xticks(ax, -100:100:500);
end

% --------------------------------------------------------------------------

function format_layer_axis(ax, n_layers, font_ticks)
    % Show CNN layers in forward order from top to bottom. Force both layer
    % endpoints to be labelled, with a few intermediate ticks for context.
    max_tick_count = min(6, n_layers);
    layer_ticks = unique([1, round(linspace(1, n_layers, max_tick_count)), n_layers]);
    set(ax, 'YDir', 'reverse', 'YLim', [0.5, n_layers + 0.5], ...
        'YTick', layer_ticks, 'FontSize', font_ticks, 'LineWidth', 1);
end

% --------------------------------------------------------------------------

function style_colorbar(cb, font_ticks, font_labels)
    cb.FontSize = font_ticks;
    cb.LineWidth = 1;
    cb.Label.FontSize = font_labels;
    cb.Label.FontWeight = 'bold';
    % Keep the vertical label clear of the exponent/multiplier printed at
    % the top of the colourbar (especially in the rightmost Delta-RSA column).
    cb.Label.Units = 'normalized';
    label_pos = cb.Label.Position;
    label_pos(1) = label_pos(1) + 0.28;
    cb.Label.Position = label_pos;
end

% --------------------------------------------------------------------------

function format_rsa_colorbar(cb, common_clim)
    tick_step = 0.005;
    first_tick = ceil(common_clim(1) / tick_step) * tick_step;
    last_tick = floor(common_clim(2) / tick_step) * tick_step;
    cb.Ticks = first_tick:tick_step:last_tick;
    cb.Ruler.Exponent = -3;
end

% --------------------------------------------------------------------------

function overlay_clusters(cond_cr, time_axis, n_layers)
    % Draw black horizontal lines for significant clusters on the current axes.
    if isempty(cond_cr) || ~isfield(cond_cr, 'observed_clusters')
        return;
    end
    clusters = cond_cr.observed_clusters;
    sig_mask = cond_cr.significant_mask;
    if isempty(clusters) || isempty(sig_mask) || ~any(sig_mask)
        return;
    end
    for ci = 1:length(clusters)
        if sig_mask(ci) && clusters(ci).layer <= n_layers
            t1 = time_axis(clusters(ci).time_range(1));
            t2 = time_axis(clusters(ci).time_range(2));
            ly = clusters(ci).layer;
            plot([t1 t2], [ly ly], 'k-', 'LineWidth', 3);
        end
    end
end

% --------------------------------------------------------------------------

function cmap = redblue_cmap(n)
    % Diverging red-blue colormap centred on white (for Δρ panels).
    h = floor(n / 2);
    % Blue → White (negative half)
    r_neg = linspace(0.0, 1.0, h);
    g_neg = linspace(0.0, 1.0, h);
    b_neg = ones(1, h);
    % White → Red (positive half)
    r_pos = ones(1, h);
    g_pos = linspace(1.0, 0.0, h);
    b_pos = linspace(1.0, 0.0, h);

    cmap = [ [r_neg, r_pos]', [g_neg, g_pos]', [b_neg, b_pos]' ];
end
