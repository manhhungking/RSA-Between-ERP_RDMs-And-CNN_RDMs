%% Exploratory diagnosis of bad-attended versus bad-distracted RSA
% Run after Generate_Condition_ROI_Analysis.m. Does not alter canonical outputs.
% Temporal clusters connect adjacent 4-ms samples within one CNN layer.
% A single maximum absolute cluster mass across both contrasts, signs,
% layers, and 0:596-ms time points controls the exploratory family.
clear; clc;
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
cache_file = fullfile(repo_dir, 'RSA_Outputs', 'cache', ...
    'RSA_timecourse_data_cache_resnet50_places365_rdm.mat');
old_file = fullfile(repo_dir, 'RSA_Outputs', 'ResNet50-Places365', ...
    'ResNet50-Timecourse-ClusterPermutation-TimeOnly', ...
    'cluster_permutation_results.mat');
out_dir = fullfile(repo_dir, 'RSA_Outputs', 'Condition_ROI', 'Exploratory_BA_Diagnosis');
if ~isfolder(out_dir), mkdir(out_dir); end
S = load(cache_file, 'timecourse_RSA', 'time_points', 'representation_type');
assert(isequal(size(S.timecourse_RSA), [34 49 4 175]));
assert(isequal(double(S.time_points(:)'), -100:4:596));
assert(contains(lower(string(S.representation_type)), 'rdm'));
time_mask = S.time_points >= 0;
times = double(S.time_points(time_mask));
data = double(S.timecourse_RSA(:, :, :, time_mask));
assert(all(isfinite(data), 'all'), 'Missing RSA values require paired-cell handling.');
n = size(data, 1); n_layers = size(data, 2); n_times = size(data, 4);
assert(n == 34 && n_layers == 49 && n_times == 150);
conditions = ["GA", "BA", "GD", "BD"];
contrast_names = ["BA_minus_BD", "Attention_x_Representativeness"];
weights = [0 1 0 -1; 1 -1 -1 1];
num_perm = 10000; cluster_alpha = .05; min_size = 2;
rng(20241025, 'twister');
tcrit = tinv(1-cluster_alpha/2, n-1);

% Diagnostics before thresholding, for each condition/layer/time point.
mean_maps = reshape(mean(data, 1), [n_layers 4 n_times]);
sd_maps = reshape(std(data, 0, 1), [n_layers 4 n_times]);
sem_maps = sd_maps / sqrt(n);
t_maps = mean_maps ./ sem_maps;
t_maps(~isfinite(t_maps)) = 0;
early = times >= 80 & times <= 200;
late = times >= 250 & times <= 350;
Condition = conditions';
MeanEarlyRSA = nan(4,1); MeanLateRSA = nan(4,1);
MeanBetweenParticipantSD_Early = nan(4,1);
PositiveSupraThresholdCells_Early = zeros(4,1);
LongestPositiveRun_Early_ms = zeros(4,1);
for c = 1:4
    M = reshape(mean_maps(:,c,:), n_layers,n_times);
    V = reshape(sd_maps(:,c,:), n_layers,n_times);
    T = reshape(t_maps(:,c,:), n_layers,n_times);
    MeanEarlyRSA(c) = mean(M(:,early),'all');
    MeanLateRSA(c) = mean(M(:,late),'all');
    MeanBetweenParticipantSD_Early(c) = mean(V(:,early),'all');
    PositiveSupraThresholdCells_Early(c) = nnz(T(:,early) > tinv(.95,n-1));
    longest = 0;
    for layer = 1:n_layers
        mask = T(layer,early) > tinv(.95,n-1);
        edges = diff([false mask false]);
        starts = find(edges == 1); ends = find(edges == -1)-1;
        if ~isempty(starts), longest = max(longest,max(ends-starts+1)); end
    end
    LongestPositiveRun_Early_ms(c) = 4*longest;
end
diagnostics = table(Condition,MeanEarlyRSA,MeanLateRSA, ...
    MeanBetweenParticipantSD_Early,PositiveSupraThresholdCells_Early, ...
    LongestPositiveRun_Early_ms);
writetable(diagnostics,fullfile(out_dir,'condition_diagnostics.csv'));

% Compare the original condition-wise thresholded outputs descriptively.
old = load(old_file, 'cluster_results','selected_times','MIN_CLUSTER_SIZE');
assert(old.MIN_CLUSTER_SIZE == 2);
legacy_rows = struct([]);
old_names = {'good_attended','bad_attended','good_distracted','bad_distracted'};
for c=1:4
    old_result = old.cluster_results.(old_names{c});
    clusters = old_result.observed_clusters;
    sig = clusters([clusters.pval] < .05);
    starts = nan(numel(sig),1); ends = starts; masses = starts;
    for k=1:numel(sig)
        starts(k)=old.selected_times(sig(k).time_range(1));
        ends(k)=old.selected_times(sig(k).time_range(2));
        masses(k)=sig(k).mass;
    end
    early_sig = starts <= 200 & ends >= 80;
    legacy_rows(c).Condition=conditions(c);
    legacy_rows(c).SignificantClustersAllTime=numel(sig);
    legacy_rows(c).SignificantClustersIntersectingEarly=nnz(early_sig);
    legacy_rows(c).LargestSignificantClusterMass=max([0;masses(early_sig)]);
end
legacy_summary=struct2table(legacy_rows);
writetable(legacy_summary,fullfile(out_dir,'legacy_cluster_summary.csv'));

% Participant-level contrasts: participants x layer x time.
contrasts = nan(n,n_layers,n_times,2);
for k=1:2
    contrasts(:,:,:,k)=0;
    for c=1:4
        if weights(k,c) ~= 0
            contrasts(:,:,:,k)=contrasts(:,:,:,k)+ ...
                weights(k,c)*reshape(data(:,:,c,:),n,n_layers,n_times);
        end
    end
end
X = reshape(contrasts,n,[]);
observed = calculate_t(X,n);
observed_map = reshape(observed,n_layers,n_times,2);
observed_clusters = find_temporal_clusters(observed_map,tcrit,min_size,times);
null_max = zeros(num_perm,1);
sum_squares = sum(X.^2,1);
for perm=1:num_perm
    flips = 2*(rand(n,1)>.5)-1;
    mu = (flips'*X)/n;
    variance = max((sum_squares-n*mu.^2)/(n-1),eps);
    tmap = reshape(mu./sqrt(variance/n),n_layers,n_times,2);
    found = find_temporal_clusters(tmap,tcrit,min_size,times);
    if ~isempty(found), null_max(perm)=max([found.Mass]); end
    if mod(perm,2000)==0, fprintf('Permutation %d/%d\n',perm,num_perm); end
end
for k=1:numel(observed_clusters)
    observed_clusters(k).PCorrected = ...
        (1+nnz(null_max>=observed_clusters(k).Mass))/(num_perm+1);
end
if isempty(observed_clusters)
    cluster_table=table();
else
    cluster_table=struct2table(observed_clusters);
end
writetable(cluster_table,fullfile(out_dir,'direct_contrast_clusters.csv'));
save(fullfile(out_dir,'exploratory_cluster_results.mat'), ...
    'observed_map','mean_maps','sd_maps','sem_maps','t_maps', ...
    'observed_clusters','null_max','times','weights','contrast_names', ...
    'num_perm','tcrit','min_size','-v7.3');

% Paper figure: condition means, direct contrast maps, and paired participant
% distributions in the fixed early ROI. No significance is inferred from maps.
fig=figure('Color','w','Position',[100 100 1450 950]);
tiledlayout(fig,3,3,'TileSpacing','compact','Padding','compact');
for c=1:4
    nexttile; imagesc(times,1:n_layers,reshape(mean_maps(:,c,:),n_layers,n_times));
    set(gca,'YDir','reverse'); clim([-.006 .016]); colorbar;
    title(conditions(c)); xlabel('Time (ms)'); ylabel('CNN layer');
    xline(0,'k--'); set(gca,'FontSize',11);
end
for k=1:2
    nexttile; imagesc(times,1:n_layers,reshape(mean(contrasts(:,:,:,k),1),n_layers,n_times));
    set(gca,'YDir','reverse'); clim([-.006 .006]); colorbar;
    title(strrep(contrast_names(k),'_',' ')); xlabel('Time (ms)'); ylabel('CNN layer');
    xline(0,'k--'); set(gca,'FontSize',11);
end
for c=[2 4]
    nexttile; M=reshape(mean_maps(:,c,:),n_layers,n_times);
    V=reshape(sd_maps(:,c,:),n_layers,n_times);
    plot(times,mean(M,1),'LineWidth',2); hold on;
    plot(times,mean(V,1),'LineWidth',1.5);
    xlim([0 596]); xlabel('Time (ms)'); ylabel('RSA / between-participant SD');
    title(conditions(c)); legend({'Mean RSA','Mean SD'},'Location','best');
    set(gca,'FontSize',11);
end
nexttile;
early_scores=squeeze(mean(mean(data(:,:,:,early),4),2));
scatter(early_scores(:,2),early_scores(:,4),35,'filled'); hold on;
lims=[min(early_scores(:,[2 4]),[],'all') max(early_scores(:,[2 4]),[],'all')];
plot(lims,lims,'k--'); xlim(lims); ylim(lims); axis square;
xlabel('BA RSA 80–200 ms'); ylabel('BD RSA 80–200 ms');
title('Participants (N=34)'); set(gca,'FontSize',11);
exportgraphics(fig,fullfile(out_dir,'BA_BD_diagnostic_figure.pdf'),'ContentType','vector');
exportgraphics(fig,fullfile(out_dir,'BA_BD_diagnostic_figure.png'),'Resolution',300);
close(fig);
fprintf('Saved exploratory diagnosis to %s\n',out_dir);

function t=calculate_t(X,n)
    mu=mean(X,1); variance=var(X,0,1);
    t=mu./sqrt(variance/n); t(~isfinite(t))=0;
end
function clusters=find_temporal_clusters(tmap,tcrit,min_size,times)
    clusters=struct('Contrast',{},'Layer',{},'Sign',{},'Start_ms',{}, ...
        'End_ms',{},'Duration_ms',{},'Samples',{},'Mass',{},'PCorrected',{});
    for k=1:size(tmap,3)
        for layer=1:size(tmap,1)
            row=reshape(tmap(layer,:,k),1,[]);
            for s=[-1 1]
                mask=s*row>tcrit;
                edges=diff([false mask false]);
                starts=find(edges==1); ends=find(edges==-1)-1;
                for j=1:numel(starts)
                    count=ends(j)-starts(j)+1;
                    if count<min_size, continue; end
                    idx=numel(clusters)+1;
                    clusters(idx).Contrast=k;
                    clusters(idx).Layer=layer;
                    clusters(idx).Sign=s;
                    clusters(idx).Start_ms=times(starts(j));
                    clusters(idx).End_ms=times(ends(j));
                    clusters(idx).Duration_ms=4*count;
                    clusters(idx).Samples=count;
                    clusters(idx).Mass=sum(s*row(starts(j):ends(j)));
                    clusters(idx).PCorrected=NaN;
                end
            end
        end
    end
end
