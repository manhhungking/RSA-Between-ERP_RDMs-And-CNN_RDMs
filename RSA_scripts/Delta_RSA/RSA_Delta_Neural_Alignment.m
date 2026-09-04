%% Delta RSA Analysis & Neural Alignment Score (NAS)
% Generates Figures 5, 6, 7 from the paper and computes Table 2 (NAS)
%
% Delta RSA (Eq. 4):
%   Δρ_m(s,c,l,t) = ρ_{m,Places365}(s,c,l,t) - ρ_{m,ImageNet}(s,c,l,t)
%   Positive = stronger EEG-CNN alignment for Places365-pretrained model
%   Negative = stronger alignment for ImageNet-pretrained model
%
% Neural Alignment Metrics (Eqs. 5-8):
%   Peak RSA (ρ*_m)                - max grand-avg RSA, post-stim window
%   Cluster Coverage (φ_m)         - proportion of (layer×condition×timepoint) triples in a sig cluster
%   NAS_m = 0.5 × (norm(ρ*) + norm(φ)) ∈ [0, 1]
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

if ~exist(FIGURES_DIR, 'dir')
    mkdir(FIGURES_DIR);
end

ARCHITECTURES    = {'AlexNet', 'ResNet18', 'ResNet50'};
DATASETS         = {'Places365', 'ImageNet'};
CONDITIONS       = {'good_attended', 'bad_attended', 'good_distracted', 'bad_distracted'};
CONDITION_LABELS = {'Good Attended', 'Bad Attended', 'Good Distracted', 'Bad Distracted'};

% Time axis: -100 to 596 ms at 4 ms resolution (175 timepoints)
TIME_AXIS        = -100:4:596;
NUM_TIMEPOINTS   = length(TIME_AXIS);   % 175
NUM_PARTICIPANTS = 34;
POST_STIM_MASK   = TIME_AXIS >= 0;      % For peak RSA computation (Eq. 5)

% Permutation test parameters (matching individual model scripts)
NUM_PERMUTATIONS    = 10000;
CLUSTER_ALPHA       = 0.05;   % Uncorrected threshold for cluster forming
CLUSTER_P_THRESHOLD = 0.05;   % Cluster-level significance
MIN_CLUSTER_SIZE    = 2;      % Minimum timepoints per cluster

fprintf('=================================================================\n');
fprintf('DELTA RSA ANALYSIS & NEURAL ALIGNMENT SCORE\n');
fprintf('=================================================================\n');
fprintf('Output directory: %s\n', FIGURES_DIR);
fprintf('Architectures   : %s\n', strjoin(ARCHITECTURES, ', '));
fprintf('Permutations    : %d\n', NUM_PERMUTATIONS);
fprintf('=================================================================\n\n');

%% ============================================================================
%  FILE PATH MAPPING
%% ============================================================================

% Cache files (in RSA_Outputs/cache)
CACHE_FILES.AlexNet.Places365  = 'RSA_timecourse_data_cache_alexnet_places365.mat';
CACHE_FILES.AlexNet.ImageNet   = 'RSA_timecourse_data_cache_alexnet_imagenet.mat';
CACHE_FILES.ResNet18.Places365 = 'RSA_timecourse_data_cache_resnet18_places365.mat';
CACHE_FILES.ResNet18.ImageNet  = 'RSA_timecourse_data_cache_resnet18_imagenet.mat';
CACHE_FILES.ResNet50.Places365 = 'RSA_timecourse_data_cache_resnet50_places365.mat';
CACHE_FILES.ResNet50.ImageNet  = 'RSA_timecourse_data_cache_resnet50_imagenet.mat';

%% ============================================================================
%  MAIN ANALYSIS LOOP  (one pass per architecture)
%% ============================================================================

% Pre-allocate NAS metric storage (6 model×dataset combinations)
model_keys  = {};
peak_rsa_v  = [];
phi_v       = [];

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
        if strcmp(arch, 'AlexNet') && size(rsa_arrays.(ds), 2) > 5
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

    % ------------------------------------------------------------------
    % 5. Generate combined figure (Figs 5 / 6 / 7 style)
    % ------------------------------------------------------------------
    fig_path = fullfile(FIGURES_DIR, sprintf('%s_DeltaRSA_AllConditions.png', arch));
    generate_combined_figure(arch, grand_avg, delta_3d, cp_results, delta_cp, ...
        TIME_AXIS, n_layers, CONDITIONS, CONDITION_LABELS, fig_path);
    fprintf('Saved figure: %s\n', fig_path);

    % ------------------------------------------------------------------
    % 6. Compute Neural Alignment Metrics (Eqs. 5-6) for both datasets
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

        % φ_m — cluster coverage proportion:
        %   proportion of (condition × layer × timepoint) triples where t
        %   belongs to a statistically significant temporal cluster.
        %   φ_m = 1/(|C|·|L_m|·|T|) ΣΣΣ 1[t in sig cluster for (m,c,l)]
        %   ∈ [0,1]; longer / more clusters → higher score.
        n_sig_timepoints = 0;
        total_timepoints = length(CONDITIONS) * n_layers * NUM_TIMEPOINTS;

        if ~isempty(cp_results.(ds))
            cr = cp_results.(ds);
            for cond_idx = 1:length(CONDITIONS)
                cond = CONDITIONS{cond_idx};
                if isfield(cr, cond) && ~isempty(cr.(cond).observed_clusters)
                    clusters = cr.(cond).observed_clusters;
                    sig_mask = cr.(cond).significant_mask;
                    if any(sig_mask)
                        sig_clusters = clusters(sig_mask);
                        if isfield(sig_clusters, 'layer')
                            sig_clusters = sig_clusters([sig_clusters.layer] <= n_layers);
                        end
                        for ci = 1:length(sig_clusters)
                            % .size = number of timepoints in this cluster
                            n_sig_timepoints = n_sig_timepoints + sig_clusters(ci).size;
                        end
                    end
                end
            end
        end
        phi_v(end+1) = n_sig_timepoints / total_timepoints;  %#ok<SAGROW>

        fprintf('  NAS input  %s-%s: ρ* = %.5f,  φ_cov = %.4f\n', ...
            arch, ds, peak_rsa_v(end), phi_v(end));
    end
end

%% ============================================================================
%  NEURAL ALIGNMENT SCORE (NAS)  — Table 2
%% ============================================================================

fprintf('\n%s\n', repmat('=', 1, 60));
fprintf('NEURAL ALIGNMENT SCORE (NAS) — Table 2\n');
fprintf('%s\n\n', repmat('=', 1, 60));

% Min-max normalise across the M = 6 model-pretraining combinations (Eq. 7)
peak_norm = (peak_rsa_v - min(peak_rsa_v)) / (max(peak_rsa_v) - min(peak_rsa_v));
phi_norm  = (phi_v       - min(phi_v))      / (max(phi_v)       - min(phi_v));

% NAS (Eq. 8)
nas_vals  = 0.5 * (peak_norm + phi_norm);

% Sort: architectures grouped (ordered by max NAS descending),
%       Places365 before ImageNet within each architecture group.
arch_order = {'AlexNet', 'ResNet18', 'ResNet50'};

% Max NAS per architecture (to rank the three groups)
arch_max_nas = zeros(1, length(arch_order));
for ai = 1:length(arch_order)
    idx_p = find(strcmp(model_keys, [arch_order{ai} '_Places365']));
    idx_i = find(strcmp(model_keys, [arch_order{ai} '_ImageNet']));
    arch_max_nas(ai) = max(nas_vals([idx_p, idx_i]));
end

[~, arch_sort]  = sort(arch_max_nas, 'descend');
sorted_archs    = arch_order(arch_sort);

% Build display order: Places365 before ImageNet within each architecture
display_order = [];
for ai = 1:length(sorted_archs)
    arch  = sorted_archs{ai};
    idx_p = find(strcmp(model_keys, [arch '_Places365']));
    idx_i = find(strcmp(model_keys, [arch '_ImageNet']));
    if ~isempty(idx_p), display_order(end+1) = idx_p; end  %#ok<AGROW>
    if ~isempty(idx_i), display_order(end+1) = idx_i; end  %#ok<AGROW>
end

fprintf('%-25s  %-12s  %-12s  %-12s  %-8s\n', ...
    'Model', 'Pretrained', 'Peak RSA', 'Clust Cover', 'NAS');
fprintf('%s\n', repmat('-', 1, 72));

for i = 1:length(display_order)
    k     = display_order(i);
    parts = strsplit(model_keys{k}, '_');
    fprintf('%-25s  %-12s  %-12.5f  %-12.4f  %-8.4f\n', ...
        parts{1}, parts{2}, peak_rsa_v(k), phi_v(k), nas_vals(k));
end

% Save NAS results
T = table(model_keys(:), peak_rsa_v(:), phi_v(:), nas_vals(:), ...
    'VariableNames', {'Model', 'PeakRSA', 'ClusterCoverage', 'NAS'});
writetable(T, fullfile(FIGURES_DIR, 'neural_alignment_scores.csv'));

nas_struct.model_keys       = model_keys;
nas_struct.peak_rsa         = peak_rsa_v;
nas_struct.cluster_coverage = phi_v;
nas_struct.nas              = nas_vals;
save(fullfile(FIGURES_DIR, 'neural_alignment_scores.mat'), 'nas_struct');

fprintf('\nNAS table saved: %s\n', fullfile(FIGURES_DIR, 'neural_alignment_scores.csv'));
fprintf('Delta RSA analysis complete!\n');

%% ============================================================================
%  HELPER FUNCTIONS
%% ============================================================================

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
        time_axis, n_layers, conditions, cond_labels, save_path)
    % Paper-style figure: 4 rows (conditions) × 3 columns (P365 | ImageNet | Δρ)
    % Black horizontal segments = significant temporal clusters (within-layer).

    n_conds = length(conditions);

    % --- Global colour limits per column (shared across conditions) ---
    ga_p365_all = []; ga_inet_all = []; ga_delta_all = [];
    for ci = 1:n_conds
        cond = conditions{ci};
        ga_p365_all  = [ga_p365_all;  grand_avg.Places365.(cond)(:)]; %#ok<AGROW>
        ga_inet_all  = [ga_inet_all;  grand_avg.ImageNet.(cond)(:)];  %#ok<AGROW>
        tmp_delta    = squeeze(mean(delta_3d.(cond), 1, 'omitnan'));
        ga_delta_all = [ga_delta_all; tmp_delta(:)];                    %#ok<AGROW>
    end

    clim_p365  = [min(ga_p365_all),  max(ga_p365_all)];
    clim_inet  = [min(ga_inet_all),  max(ga_inet_all)];
    max_d      = max(abs(ga_delta_all));
    clim_delta = [-max_d, max_d];

    % --- Build figure ---
    fig = figure('Position', [50, 50, 1800, 1200], 'Color', 'white');

    for ci = 1:n_conds
        cond     = conditions{ci};
        ga_p365  = grand_avg.Places365.(cond);          % [n_layers × 175]
        ga_inet  = grand_avg.ImageNet.(cond);
        ga_delta = squeeze(mean(delta_3d.(cond), 1, 'omitnan'));

        % ---- Column 1: Places365 ----------------------------------------
        ax = subplot(n_conds, 3, (ci-1)*3 + 1);
        imagesc(time_axis, 1:n_layers, ga_p365);
        caxis(clim_p365);
        colormap(ax, jet);
        cb = colorbar; cb.Label.String = 'Spearman''s \rho';
        hold on;
        xline(0, 'k--', 'LineWidth', 1.5);
        if ~isempty(cp_results.Places365) && isfield(cp_results.Places365, cond)
            overlay_clusters(cp_results.Places365.(cond), time_axis, n_layers);
        end
        xlabel('Time (ms)');  ylabel('CNN Layer');
        title(sprintf('%s – %s\nPlaces365', arch, cond_labels{ci}), 'FontSize', 9);
        set(gca, 'YDir', 'normal', 'FontSize', 9);

        % ---- Column 2: ImageNet -----------------------------------------
        ax = subplot(n_conds, 3, (ci-1)*3 + 2);
        imagesc(time_axis, 1:n_layers, ga_inet);
        caxis(clim_inet);
        colormap(ax, jet);
        cb = colorbar; cb.Label.String = 'Spearman''s \rho';
        hold on;
        xline(0, 'k--', 'LineWidth', 1.5);
        if ~isempty(cp_results.ImageNet) && isfield(cp_results.ImageNet, cond)
            overlay_clusters(cp_results.ImageNet.(cond), time_axis, n_layers);
        end
        xlabel('Time (ms)');  ylabel('CNN Layer');
        title(sprintf('%s – %s\nImageNet', arch, cond_labels{ci}), 'FontSize', 9);
        set(gca, 'YDir', 'normal', 'FontSize', 9);

        % ---- Column 3: Δρ -----------------------------------------------
        ax = subplot(n_conds, 3, (ci-1)*3 + 3);
        imagesc(time_axis, 1:n_layers, ga_delta);
        caxis(clim_delta);
        colormap(ax, redblue_cmap(256));
        cb = colorbar; cb.Label.String = '\Delta\rho (P365 – ImageNet)';
        hold on;
        xline(0, 'k--', 'LineWidth', 1.5);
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
        xlabel('Time (ms)');  ylabel('CNN Layer');
        title({sprintf('%s – %s', arch, cond_labels{ci}), '\Delta\rho (P365 – ImageNet)'}, 'FontSize', 9);
        set(gca, 'YDir', 'normal', 'FontSize', 9);
    end

    sgtitle(sprintf('%s: RSA Heatmaps Across Layers and Time', arch), ...
        'FontSize', 13, 'FontWeight', 'bold');

    saveas(fig, save_path);
    close(fig);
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
