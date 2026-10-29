% Deterministic audit rerun of the original one-sided temporal-cluster test.
% Same threshold (p<.05 one-sided), mass=sum(t), min 2 samples, max mass
% across layers within condition, 10,000 participant-level sign flips.
% A common sign-flip schedule compares z-scored and raw sensitivity results.
clear; clc; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
conditions={'good_attended','bad_attended','good_distracted','bad_distracted'};
time_points=-100:4:596;
N_PERM=10000; RNG_SEED=20260907;
rng(RNG_SEED,'twister');
sign_flips=2*(rand(N_PERM,34)>0.5)-1;
critical_t=tinv(0.95,33);
summary_rows={};
for m=1:6
    slug=lower(strrep(models{m},'-','_'));
    variants={'rebuilt_zscore','rebuilt_raw'};
    if m==3 || m==5, variants=[{'original'},variants]; end
    for variant_idx=1:numel(variants)
        variant=variants{variant_idx};
        if strcmp(variant,'original')
            path=fullfile(repo,'RSA_Outputs','cache', ...
                ['RSA_timecourse_data_cache_' slug '_rdm.mat']);
        else
            path=fullfile(out,['cache_' variant '_' slug '.mat']);
        end
        s=load(path,'timecourse_RSA','time_points');
        assert(isequal(double(s.time_points(:)'),time_points));
        Xall=double(s.timecourse_RSA);
        assert(size(Xall,1)==34 && size(Xall,3)==4 && ...
            size(Xall,4)==175 && all(isfinite(Xall),'all'));
        num_layers=size(Xall,2);
        cluster_results=cell(1,4); coverage=zeros(1,4);
        significant_count=zeros(1,4);
        for c=1:4
            X=squeeze(Xall(:,:,c,:));
            [observed_t,clusters,null_max]=cluster_one_condition( ...
                X,sign_flips,critical_t);
            clusters=assign_cluster_p(clusters,null_max,N_PERM);
            sig=find([clusters.p]<0.05);
            sig_mask=false(num_layers,175);
            for j=sig
                sig_mask(clusters(j).layer,clusters(j).start:clusters(j).stop)=true;
            end
            post=time_points>=0;
            coverage(c)=sum(sig_mask(:,post),'all')/(num_layers*nnz(post));
            significant_count(c)=numel(sig);
            cluster_results{c}=struct('observed_t',observed_t, ...
                'clusters',clusters,'null_max_mass',null_max, ...
                'significant_mask',sig_mask,'coverage_poststim',coverage(c));
            fprintf('%s %s %s: %d significant clusters, poststim coverage %.8f\n', ...
                models{m},variant,conditions{c},numel(sig),coverage(c));
        end
        save(fullfile(out,['clusters_' variant '_' slug '.mat']), ...
            'cluster_results','coverage','significant_count','models', ...
            'conditions','time_points','N_PERM','RNG_SEED','critical_t','-v7.3');
        summary_rows(end+1,:)={models{m},variant, ...
            significant_count(1),significant_count(2), ...
            significant_count(3),significant_count(4), ...
            coverage(1),coverage(2),coverage(3),coverage(4)}; %#ok<AGROW>
    end
    fprintf('Finished model %s, elapsed %.1f min\n',models{m},toc/60);
end
summary=cell2table(summary_rows,'VariableNames', ...
    {'model','variant','clusters_GA','clusters_BA','clusters_GD','clusters_BD', ...
    'coverage_GA','coverage_BA','coverage_GD','coverage_BD'});
writetable(summary,fullfile(out,'timeonly_cluster_sensitivity_summary.csv'));
delta_rows={};
architectures={'AlexNet','ResNet18','ResNet50'};
for a=1:3
    arch=architectures{a};
    variants={'rebuilt_zscore','rebuilt_raw'};
    if ismember(arch,{'ResNet18','ResNet50'})
        variants=[{'original'},variants];
    end
    for v=1:numel(variants)
        variant=variants{v};
        places=load_variant(arch,'Places365',variant,repo,out);
        imagenet=load_variant(arch,'ImageNet',variant,repo,out);
        delta_RSA=places-imagenet;
        L=size(delta_RSA,2);
        cluster_results=cell(1,4);
        for c=1:4
            X=squeeze(delta_RSA(:,:,c,:));
            [observed_t,clusters,null_max]=cluster_one_condition( ...
                X,sign_flips,critical_t);
            clusters=assign_cluster_p(clusters,null_max,N_PERM);
            sig=find([clusters.p]<0.05);
            sig_mask=false(L,175);
            for j=sig
                sig_mask(clusters(j).layer,clusters(j).start:clusters(j).stop)=true;
            end
            cluster_results{c}=struct('observed_t',observed_t, ...
                'clusters',clusters,'null_max_mass',null_max, ...
                'significant_mask',sig_mask);
        end
        save(fullfile(out,['delta_clusters_' variant '_' lower(arch) '.mat']), ...
            'delta_RSA','cluster_results','time_points','N_PERM','RNG_SEED', ...
            'critical_t','-v7.3');
        roi_ranges=[80 200;250 350];
        for r=1:2
            mask=time_points>=roi_ranges(r,1) & time_points<=roi_ranges(r,2);
            mean_rho=zeros(1,4); positive_prop=zeros(1,4); sig_coverage=zeros(1,4);
            for c=1:4
                tmp=mean(delta_RSA(:,:,c,mask),1);
                map=reshape(tmp,L,nnz(mask));
                mean_rho(c)=mean(map,'all');
                positive_prop(c)=mean(map>0,'all');
                sm=cluster_results{c}.significant_mask;
                sig_coverage(c)=sum(sm(:,mask),'all')/(L*nnz(mask));
            end
            delta_rows(end+1,:)={arch,variant,roi_ranges(r,1),roi_ranges(r,2), ...
                mean(mean_rho),mean(positive_prop),mean(sig_coverage), ...
                sig_coverage(1),sig_coverage(2),sig_coverage(3),sig_coverage(4)}; %#ok<AGROW>
            fprintf('Delta %s %s ROI %d-%d: mean rho %.8f, significant coverage %.8f\n', ...
                arch,variant,roi_ranges(r,:),mean(mean_rho),mean(sig_coverage));
        end
    end
end
delta_summary=cell2table(delta_rows,'VariableNames', ...
    {'architecture','variant','roi_start_ms','roi_end_ms', ...
    'mean_delta_rsa','positive_area_proportion','significant_delta_coverage', ...
    'coverage_GA','coverage_BA','coverage_GD','coverage_BD'});
writetable(delta_summary,fullfile(out,'delta_roi_cluster_sensitivity_summary.csv'));
fprintf('Audit cluster reruns complete in %.1f min\n',toc/60);

function X=load_variant(arch,pretraining,variant,repo,out)
    slug=lower([arch '_' pretraining]);
    if strcmp(variant,'original')
        path=fullfile(repo,'RSA_Outputs','cache', ...
            ['RSA_timecourse_data_cache_' slug '_rdm.mat']);
    else
        path=fullfile(out,['cache_' variant '_' slug '.mat']);
    end
    s=load(path,'timecourse_RSA'); X=double(s.timecourse_RSA);
end

function [observed_t,clusters,null_max]=cluster_one_condition(X,flips,critical_t)
    [n,L,T]=size(X); assert(n==34 && T==175);
    Xflat=reshape(X,n,L*T);
    persistent preflight_done;
    if isempty(preflight_done)
        signed=X.*reshape(flips(1,:)',[34 1 1]);
        direct=squeeze(mean(signed,1))./(squeeze(std(signed,0,1))/sqrt(n));
        formula=reshape(tmap_from_signed_sum(flips(1,:)*Xflat, ...
            sum(Xflat.^2,1),n),L,T);
        assert(max(abs(direct-formula),[],'all')<1e-9);
        preflight_done=true;
    end
    observed_t=reshape(tmap_from_signed_sum(sum(Xflat,1),sum(Xflat.^2,1),n),L,T);
    clusters=observed_clusters(observed_t,critical_t);
    N=size(flips,1); null_max=zeros(N,1); sumsq=sum(Xflat.^2,1);
    block=200;
    for start=1:block:N
        stop=min(start+block-1,N);
        signed_sum=flips(start:stop,:)*Xflat;
        t_batch=tmap_from_signed_sum(signed_sum,sumsq,n);
        for row=1:size(t_batch,1)
            tmap=reshape(t_batch(row,:),L,T);
            flat=reshape([tmap';zeros(1,L)],[],1);
            above=flat>critical_t;
            edge=diff([false;above;false]);
            starts=find(edge==1); ends=find(edge==-1)-1;
            good=(ends-starts+1)>=2;
            if any(good)
                cs=[0;cumsum(flat)];
                masses=cs(ends(good)+1)-cs(starts(good));
                null_max(start+row-1)=max(masses);
            end
        end
    end
end

function t=tmap_from_signed_sum(signed_sum,sumsq,n)
    mean_signed=signed_sum/n;
    variance=(sumsq-signed_sum.^2/n)/(n-1);
    t=mean_signed./sqrt(variance/n);
    t(~isfinite(t))=0;
end

function clusters=observed_clusters(tmap,critical_t)
    [L,~]=size(tmap);
    clusters=struct('layer',{},'start',{},'stop',{},'size',{},'mass',{},'p',{});
    for layer=1:L
        row=tmap(layer,:); above=row>critical_t;
        edge=diff([false,above,false]);
        starts=find(edge==1); stops=find(edge==-1)-1;
        for j=1:numel(starts)
            span=stops(j)-starts(j)+1;
            if span<2, continue; end
            clusters(end+1)=struct('layer',layer,'start',starts(j), ...
                'stop',stops(j),'size',span, ...
                'mass',sum(row(starts(j):stops(j))),'p',NaN); %#ok<AGROW>
        end
    end
end

function clusters=assign_cluster_p(clusters,null_max,N)
    for j=1:numel(clusters)
        clusters(j).p=(sum(null_max>=clusters(j).mass)+1)/(N+1);
    end
end
