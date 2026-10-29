% Run_Canonical_Eye0p80_Inference
% Canonical downstream inference for the ICLabel Eye >= .80 ERP rebuild.
%
% This script NEVER constructs a new result from a legacy EEG-RSA cache.
% Legacy caches are loaded only after all canonical results are computed, for
% a matched-definition sensitivity comparison.  Statistical definitions:
%   * one-sided one-sample t tests against zero; BY-FDR over L x C x T/model
%   * temporal clusters: one-sided p<.05 forming threshold, min 2 samples,
%     mass=sum(t), 10,000 participant sign flips, max mass across layers
%   * ROI tests: 10,000 two-sided sign flips, 80-200 and 250-350 ms
%   * peak: mean across conditions of each poststimulus condition maximum
%   * coverage: significant poststimulus cluster cells/(C x L x T_post)

clear; clc; close all; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
canonical_root=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026');
cache_root=fullfile(canonical_root,'cache');
legacy_root=fullfile(repo,'RSA_Outputs','Archive_Legacy_PreEye0p80_20261029','cache');
stats_root=fullfile(canonical_root,'Statistics');
table_root=fullfile(canonical_root,'Tables');
figure_root=fullfile(canonical_root,'Figures');
for p={stats_root,table_root,figure_root}, if ~isfolder(p{1}), mkdir(p{1}); end, end

models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pretraining={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365', ...
    'resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
conditions={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};
time_points=-100:4:596; post=time_points>=0;
N=34; N_PERM=10000; CLUSTER_SEED=20260907; ROI_SEED=42;
rng(CLUSTER_SEED,'twister'); cluster_flips=2*(rand(N_PERM,N)>0.5)-1;
rng(ROI_SEED,'twister'); roi_flips=2*(rand(N_PERM,N)>0.5)-1;
critical_t=tinv(.95,N-1);
% Repeated exportgraphics calls can trigger a Windows MATLAB heap failure on
% this workstation. Statistics are therefore kept process-independent from
% rendering; set true only for an interactive one-off run.
GENERATE_FIGURES=false;

summary_rows={}; fdr_rows={}; comparison_rows={}; roi_rows={}; layer_rows={};
canonical=cell(6,1); legacy=cell(6,1); clusters_new=cell(6,4); clusters_old=cell(6,4);

for m=1:6
    new_file=fullfile(cache_root,['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']);
    old_file=fullfile(legacy_root,['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']);
    ns=load(new_file); os=load(old_file,'timecourse_RSA','time_points');
    X=double(ns.timecourse_RSA); Xold=double(os.timecourse_RSA);
    assert(isequal(size(X),size(Xold)) && size(X,1)==N && size(X,3)==4 && size(X,4)==175);
    assert(isequal(double(ns.time_points(:)'),time_points));
    assert(all(isfinite(X),'all'),'Canonical cache contains nonfinite RSA values.');
    canonical{m}=X; legacy{m}=Xold; L=size(X,2);

    [tmap,pmap]=onesample_t(X);
    [by_mask,qmap]=by_fdr(pmap,.05);
    [told,pold]=onesample_t(Xold); %#ok<ASGLU>
    [by_old,~]=by_fdr(pold,.05);

    coverage=zeros(1,4); coverage_old=zeros(1,4); ncl=zeros(1,4); ncl_old=zeros(1,4);
    for c=1:4
        fprintf('Cluster %s-%s, %s ...\n',models{m},pretraining{m},conditions{c});
        clusters_new{m,c}=cluster_one_condition(squeeze(X(:,:,c,:)),cluster_flips,critical_t);
        clusters_old{m,c}=cluster_one_condition(squeeze(Xold(:,:,c,:)),cluster_flips,critical_t);
        coverage(c)=nnz(clusters_new{m,c}.significant_mask(:,post))/(L*nnz(post));
        coverage_old(c)=nnz(clusters_old{m,c}.significant_mask(:,post))/(L*nnz(post));
        ncl(c)=clusters_new{m,c}.n_significant;
        ncl_old(c)=clusters_old{m,c}.n_significant;
        fdr_rows(end+1,:)={models{m},pretraining{m},conditions{c}, ...
            nnz(by_mask(:,c,:)),L*175,nnz(by_old(:,c,:)), ...
            nnz(by_mask(:,c,:)~=by_old(:,c,:)),ncl(c),coverage(c)}; %#ok<AGROW>
    end
    condition_peak=squeeze(max(max(mean(X,1),[],2),[],4));
    % Explicit poststimulus peak (avoid max over the pre-stimulus samples).
    condition_peak=zeros(1,4); condition_peak_old=zeros(1,4);
    for c=1:4
        condition_peak(c)=max(mean(X(:,:,c,post),1),[],'all');
        condition_peak_old(c)=max(mean(Xold(:,:,c,post),1),[],'all');
    end
    peak=mean(condition_peak); peak_old=mean(condition_peak_old);
    model_coverage=mean(coverage); old_coverage=mean(coverage_old);
    summary_rows(end+1,:)={models{m},pretraining{m},L,peak,model_coverage, ...
        sum(ncl),nnz(by_mask),peak_old,old_coverage,sum(ncl_old),nnz(by_old)}; %#ok<AGROW>
    d=X-Xold;
    comparison_rows(end+1,:)={models{m},pretraining{m},max(abs(d),[],'all'), ...
        mean(abs(d),'all'),sqrt(mean(d.^2,'all')),corr(X(:),Xold(:)), ...
        peak-peak_old,model_coverage-old_coverage,nnz(by_mask~=by_old)}; %#ok<AGROW>

    % Model-level and layer-level condition ROI contrasts.
    contrasts={"Attention",[.5 .5 -.5 -.5]; ...
        "Representativeness",[.5 -.5 .5 -.5]; ...
        "Interaction",[1 -1 -1 1]; "BA-BD",[0 1 0 -1]};
    rois=[80 200;250 350];
    model_family_rows=[];
    layer_family_start=size(layer_rows,1)+1;
    for r=1:2
        tm=time_points>=rois(r,1) & time_points<=rois(r,2);
        participant_condition=squeeze(mean(X(:,:,:,tm),[2 4])); % N x 4
        participant_layer=squeeze(mean(X(:,:,:,tm),4));          % N x L x 4
        for k=1:4
            values=participant_condition*contrasts{k,2}';
            [pperm,tval,dz]=signflip_test(values,roi_flips);
            roi_rows(end+1,:)={models{m},pretraining{m},rois(r,1),rois(r,2), ...
                char(contrasts{k,1}),mean(values),tval,pperm,dz,NaN,false}; %#ok<AGROW>
            model_family_rows(end+1)=size(roi_rows,1); %#ok<AGROW>
            for l=1:L
                lv=squeeze(participant_layer(:,l,:))*contrasts{k,2}';
                [lp,lt,ld]=signflip_test(lv,roi_flips);
                layer_rows(end+1,:)={models{m},pretraining{m},l,rois(r,1),rois(r,2), ...
                    char(contrasts{k,1}),mean(lv),lt,lp,ld,NaN,false}; %#ok<AGROW>
            end
        end
    end
    q=by_adjust(cell2mat(roi_rows(model_family_rows,8)));
    for j=1:numel(model_family_rows)
        roi_rows{model_family_rows(j),10}=q(j); roi_rows{model_family_rows(j),11}=q(j)<.05;
    end
    idx=layer_family_start:size(layer_rows,1); lq=by_adjust(cell2mat(layer_rows(idx,9)));
    for j=1:numel(idx), layer_rows{idx(j),11}=lq(j); layer_rows{idx(j),12}=lq(j)<.05; end

    result=struct('model',models{m},'pretraining',pretraining{m},'time_points',time_points, ...
        'tmap',tmap,'pmap',pmap,'qmap_BY',qmap,'significant_BY',by_mask, ...
        'cluster_results',{clusters_new(m,:)},'peak_RSA',peak, ...
        'condition_peaks',condition_peak,'cluster_coverage',model_coverage, ...
        'condition_coverage',coverage,'definition_version','canonical-eye0p80-2026-10-29');
    save(fullfile(stats_root,[slugs{m} '_canonical_inference.mat']),'result','-v7.3');
    if GENERATE_FIGURES
        make_model_figure(X,tmap,by_mask,clusters_new(m,:),time_points,conditions, ...
            models{m},pretraining{m},fullfile(figure_root,[slugs{m} '_time_resolved_RSA']));
    end
    fprintf('Finished %s-%s (%.1f min)\n',models{m},pretraining{m},toc/60);
end

% Matched-architecture participant-wise Places365 minus ImageNet delta RSA.
delta_rows={}; delta_cluster_rows={};
for a=1:3
    pidx=2*a-1; iidx=2*a; D=canonical{pidx}-canonical{iidx};
    Dold=legacy{pidx}-legacy{iidx}; L=size(D,2); dc=cell(1,4); dcold=cell(1,4);
    delta_family_start=size(delta_rows,1)+1;
    for c=1:4
        dc{c}=cluster_one_condition(squeeze(D(:,:,c,:)),cluster_flips,critical_t);
        dcold{c}=cluster_one_condition(squeeze(Dold(:,:,c,:)),cluster_flips,critical_t);
        delta_cluster_rows(end+1,:)={models{pidx},conditions{c},dc{c}.n_significant, ...
            nnz(dc{c}.significant_mask(:,post))/(L*nnz(post)),dcold{c}.n_significant, ...
            nnz(dcold{c}.significant_mask(:,post))/(L*nnz(post)), ...
            nnz(dc{c}.significant_mask~=dcold{c}.significant_mask)}; %#ok<AGROW>
    end
    rois=[80 200;250 350];
    for r=1:2
        tm=time_points>=rois(r,1)&time_points<=rois(r,2);
        for c=1:4
            vals=squeeze(mean(D(:,:,c,tm),[2 4]));
            [pp,tt,dd]=signflip_test(vals,roi_flips);
            delta_rows(end+1,:)={models{pidx},conditions{c},rois(r,1),rois(r,2), ...
                mean(vals),mean(mean(D(:,:,c,tm),1)>0,'all'), ...
                nnz(dc{c}.significant_mask(:,tm))/(L*nnz(tm)),tt,pp,dd,NaN,false}; %#ok<AGROW>
        end
    end
    didx=delta_family_start:size(delta_rows,1); dq=by_adjust(cell2mat(delta_rows(didx,9)));
    for j=1:numel(didx), delta_rows{didx(j),11}=dq(j); delta_rows{didx(j),12}=dq(j)<.05; end
    save(fullfile(stats_root,[lower(models{pidx}) '_delta_canonical.mat']), ...
        'D','dc','time_points','N_PERM','CLUSTER_SEED','-v7.3');
    if GENERATE_FIGURES
        make_delta_figure(D,dc,time_points,conditions,models{pidx}, ...
            fullfile(figure_root,[lower(models{pidx}) '_delta_RSA']));
    end
end

summary=cell2table(summary_rows,'VariableNames',{'Model','Pretraining','Layers', ...
    'PeakRSA','ClusterCoverage','SignificantClusters','BYSignificantCells', ...
    'LegacyPeakRSA','LegacyClusterCoverage','LegacySignificantClusters','LegacyBYSignificantCells'});
fdr_summary=cell2table(fdr_rows,'VariableNames',{'Model','Pretraining','Condition', ...
    'BYSignificantCells','TotalCells','LegacyBYSignificantCells','ChangedBYCells', ...
    'SignificantClusters','PoststimClusterCoverage'});
cache_comparison=cell2table(comparison_rows,'VariableNames',{'Model','Pretraining', ...
    'MaxAbsDifference','MeanAbsDifference','RMSE','Correlation','PeakChange', ...
    'CoverageChange','ChangedBYCells'});
roi_results=cell2table(roi_rows,'VariableNames',{'Model','Pretraining','ROIStartMs','ROIEndMs', ...
    'Contrast','MeanContrast','T','PPermutation','CohenDz','Q_BY','Significant_BY'});
layer_results=cell2table(layer_rows,'VariableNames',{'Model','Pretraining','Layer','ROIStartMs', ...
    'ROIEndMs','Contrast','MeanContrast','T','PPermutation','CohenDz','Q_BY','Significant_BY'});
delta_roi=cell2table(delta_rows,'VariableNames',{'Model','Condition','ROIStartMs','ROIEndMs', ...
    'MeanDeltaRho','PositiveAreaProportion','SignificantDeltaCoverage','T','PPermutation','CohenDz', ...
    'Q_BY','Significant_BY'});
delta_cluster=cell2table(delta_cluster_rows,'VariableNames',{'Model','Condition', ...
    'SignificantClusters','PoststimCoverage','LegacySignificantClusters', ...
    'LegacyPoststimCoverage','ChangedMaskCells'});

writetable(summary,fullfile(table_root,'canonical_peak_coverage.csv'));
writetable(fdr_summary,fullfile(table_root,'canonical_BY_FDR_cluster_summary.csv'));
writetable(cache_comparison,fullfile(table_root,'canonical_vs_legacy_cache_comparison.csv'));
writetable(roi_results,fullfile(table_root,'canonical_condition_ROI_model_level.csv'));
writetable(layer_results,fullfile(table_root,'canonical_condition_ROI_layer_level.csv'));
writetable(delta_roi,fullfile(table_root,'canonical_delta_RSA_ROI.csv'));
writetable(delta_cluster,fullfile(table_root,'canonical_delta_RSA_cluster_comparison.csv'));
save(fullfile(stats_root,'canonical_all_downstream_results.mat'),'summary','fdr_summary', ...
    'cache_comparison','roi_results','layer_results','delta_roi','delta_cluster', ...
    'clusters_new','clusters_old','N_PERM','CLUSTER_SEED','ROI_SEED','critical_t','-v7.3');
fprintf('Canonical inference complete in %.1f min.\n',toc/60);

function [tmap,pmap]=onesample_t(X)
    n=size(X,1); mu=squeeze(mean(X,1)); se=squeeze(std(X,0,1))/sqrt(n);
    tmap=mu./se; tmap(~isfinite(tmap))=0; pmap=1-tcdf(tmap,n-1);
end

function [mask,qmap]=by_fdr(pmap,alpha)
    q=by_adjust(pmap(:)); qmap=reshape(q,size(pmap)); mask=qmap<alpha;
end

function q=by_adjust(p)
    shape=size(p); p=p(:); m=numel(p); [sp,ord]=sort(p); cm=sum(1./(1:m));
    raw=sp.*m.*cm./(1:m)'; adj=flipud(cummin(flipud(raw))); adj=min(adj,1);
    q=zeros(m,1); q(ord)=adj; q=reshape(q,shape);
end

function out=cluster_one_condition(X,flips,critical_t)
    [n,L,T]=size(X); Xflat=reshape(X,n,L*T); sumsq=sum(Xflat.^2,1);
    observed_t=reshape(t_from_sum(sum(Xflat,1),sumsq,n),L,T);
    clusters=find_observed(observed_t,critical_t); Np=size(flips,1); null_max=zeros(Np,1);
    block=200;
    for first=1:block:Np
        last=min(first+block-1,Np); tb=t_from_sum(flips(first:last,:)*Xflat,sumsq,n);
        for rr=1:size(tb,1)
            tmap=reshape(tb(rr,:),L,T); flat=reshape([tmap';zeros(1,L)],[],1);
            edge=diff([false;flat>critical_t;false]); starts=find(edge==1); stops=find(edge==-1)-1;
            good=(stops-starts+1)>=2;
            if any(good), cs=[0;cumsum(flat)]; masses=cs(stops(good)+1)-cs(starts(good)); null_max(first+rr-1)=max(masses); end
        end
    end
    sig=false(L,T); n_sig=0;
    for j=1:numel(clusters)
        clusters(j).p=(nnz(null_max>=clusters(j).mass)+1)/(Np+1);
        if clusters(j).p<.05
            n_sig=n_sig+1; sig(clusters(j).layer,clusters(j).start:clusters(j).stop)=true;
        end
    end
    out=struct('observed_t',observed_t,'clusters',clusters,'null_max_mass',null_max, ...
        'significant_mask',sig,'n_significant',n_sig);
end

function t=t_from_sum(signed_sum,sumsq,n)
    mu=signed_sum/n; variance=(sumsq-signed_sum.^2/n)/(n-1);
    t=mu./sqrt(variance/n); t(~isfinite(t))=0;
end

function clusters=find_observed(tmap,critical_t)
    [L,~]=size(tmap); clusters=struct('layer',{},'start',{},'stop',{},'size',{},'mass',{},'p',{});
    for l=1:L
        edge=diff([false,tmap(l,:)>critical_t,false]); starts=find(edge==1); stops=find(edge==-1)-1;
        for j=1:numel(starts)
            sz=stops(j)-starts(j)+1; if sz<2, continue; end
            clusters(end+1)=struct('layer',l,'start',starts(j),'stop',stops(j), ...
                'size',sz,'mass',sum(tmap(l,starts(j):stops(j))),'p',NaN); %#ok<AGROW>
        end
    end
end

function [p,t,dz]=signflip_test(values,flips)
    values=values(:); n=numel(values); mu=mean(values); sd=std(values);
    t=mu/(sd/sqrt(n)); dz=mu/sd; perm=flips(:,1:n)*values/n;
    p=(nnz(abs(perm)>=abs(mu))+1)/(size(flips,1)+1);
end

function make_model_figure(X,tmap,by_mask,clusters,times,condition_names,model,pretraining,outbase)
    meanmap=squeeze(mean(X,1)); L=size(X,2); clim=max(abs(meanmap),[],'all');
    fig=figure('Visible','off','Color','w','Position',[40 40 1750 980]); tl=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
    for c=1:4
        ax=nexttile(tl); imagesc(ax,times,1:L,squeeze(meanmap(:,c,:))); set(ax,'YDir','reverse'); caxis(ax,[-clim clim]); colormap(ax,turbo);
        hold(ax,'on'); xline(ax,0,'--k','LineWidth',1.1); overlay_mask(ax,clusters{c}.significant_mask,times,2.3);
        overlay_mask(ax,squeeze(by_mask(:,c,:)),times,1.0,[.3 .3 .3]);
        title(ax,[condition_names{c} ' Condition'],'FontWeight','bold'); xlabel(ax,'Time (ms)'); ylabel(ax,'CNN Layer');
        yticks(ax,unique(round(linspace(1,L,min(L,6))))); set(ax,'FontSize',12,'LineWidth',1,'Box','on'); cb=colorbar(ax); ylabel(cb,'Spearman''s \rho');
    end
    title(tl,[model '–' pretraining ': canonical time-resolved RSA'],'FontSize',16,'FontWeight','bold');
    exportgraphics(fig,[outbase '.pdf'],'ContentType','vector'); exportgraphics(fig,[outbase '.png'],'Resolution',300); close(fig);
end

function make_delta_figure(D,clusters,times,condition_names,model,outbase)
    meanmap=squeeze(mean(D,1)); L=size(D,2); clim=max(abs(meanmap),[],'all');
    fig=figure('Visible','off','Color','w','Position',[40 40 1750 980]); tl=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
    for c=1:4
        ax=nexttile(tl); imagesc(ax,times,1:L,squeeze(meanmap(:,c,:))); set(ax,'YDir','reverse'); caxis(ax,[-clim clim]); colormap(ax,redblue());
        hold(ax,'on'); xline(ax,0,'--k','LineWidth',1.1); overlay_mask(ax,clusters{c}.significant_mask,times,2.3);
        title(ax,condition_names{c},'FontWeight','bold'); xlabel(ax,'Time (ms)'); ylabel(ax,'CNN Layer');
        yticks(ax,unique(round(linspace(1,L,min(L,6))))); set(ax,'FontSize',12,'LineWidth',1,'Box','on'); cb=colorbar(ax); ylabel(cb,'\Delta\rho (P365 - ImageNet)');
    end
    title(tl,[model ': participant-wise \DeltaRSA'],'FontSize',16,'FontWeight','bold');
    exportgraphics(fig,[outbase '.pdf'],'ContentType','vector'); exportgraphics(fig,[outbase '.png'],'Resolution',300); close(fig);
end

function overlay_mask(ax,mask,times,width,color)
    if nargin<5, color='k'; end
    for l=1:size(mask,1)
        edge=diff([false,mask(l,:),false]); starts=find(edge==1); stops=find(edge==-1)-1;
        for j=1:numel(starts), plot(ax,times([starts(j) stops(j)]),[l l],'-','Color',color,'LineWidth',width); end
    end
end

function cmap=redblue()
    n=256; x=linspace(0,1,n/2)'; cmap=[x x ones(n/2,1);ones(n/2,1) flipud(x) flipud(x)];
end
